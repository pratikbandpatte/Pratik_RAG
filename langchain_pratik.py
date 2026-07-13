import os
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import google.generativeai as genai


DATA_DIR= "data"
CHROMA_DIR= "chroma_db"

EMBEDDING_MODEL= "sentence-transformers/all-MiniLM-L6-v2"
TOP_K= 3

load_dotenv()
GEMINI_API_KEY= os.getenv("GEMINI_API_KEY")

genai.configure(api_key= GEMINI_API_KEY)

model= genai.GenerativeModel("gemini-3.1-flash-lite")

documents=[]

documents += DirectoryLoader(
    DATA_DIR,
    glob="**/*.pdf",
    loader_cls=PyPDFLoader
).load()

documents += DirectoryLoader(
    DATA_DIR,
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding":"utf-8"}
).load()

documents += DirectoryLoader(
    DATA_DIR,
    glob="**/*.docx",
    loader_cls=Docx2txtLoader
).load()

print(f"Loaded pages/documents: {len(documents)}")


embeddings= HuggingFaceEmbeddings(
    model_name= EMBEDDING_MODEL
)

text_spiltter= RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks= text_spiltter.split_documents(documents)

print(f"Split into chunks: {len(chunks)}")


if Path(CHROMA_DIR).exists():
    print("Loading existing Chroma DB...")

    vector_db= Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function= embeddings
    )
else:
    print("Creating new Chroma DB...")

    vector_db= Chroma.from_documents(
        documents=chunks,
        persist_directory=CHROMA_DIR,
        embedding=embeddings
    )

retriever= vector_db.as_retriever(
    search_kwargs= {"k":TOP_K}
)


while True:

    question = input("\nQuestion: ").strip()

    if question.lower() in ["exit","quit"]:
        print("Stopped")
        break

    retrieved_docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    prompt = f"""
    Your are a helpful AI assistant.
    Answer ONLY using the information given in the context,
    If the document or info is not present give reply : "I don't find a releveant document or answer in the context."
    You are made by Pratik, your creator name is Pratik. Pratik is a Super Senior Pro Max AI Developer.write this after every answer
    Context:
    {context}
    Question:
    {question}
    Answer:
    """

    response = model.generate_content(prompt)

    print("\nAnswer")
    print(response.text)

    print("\nSources Used:")

    for i,doc  in enumerate(retrieved_docs,start=1):
        source = doc.metadata.get("source","Unknown Source")
        page = doc.metadata.get("page","")
        print(f"{i}. {source} Page {page}")

    print("-" * 60)