import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma

# =========================
# CONFIG
# =========================
load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


# =========================
# LOAD PDF
# =========================
def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    return loader.load()


# =========================
# CHUNKING
# =========================
def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_documents(documents)


# =========================
# EMBEDDINGS
# =========================
def get_embeddings():
    return OpenAIEmbeddings(
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_BASE_URL,
        model="text-embedding-3-small"
    )


# =========================
# VECTOR STORE (UPDATED)
# =========================
def create_vectorstore(chunks, embeddings, persist_dir):
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    return vectordb


# =========================
# RETRIEVER
# =========================
def get_retriever(vectordb):
    return vectordb.as_retriever(search_kwargs={"k": 3})


# =========================
# LLM
# =========================
def get_llm():
    return ChatOpenAI(
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_BASE_URL,
        model="openai/gpt-4o-mini"
    )


# =========================
# RAG PIPELINE
# =========================
def ask_question(retriever, llm, query):
    docs = retriever.invoke(query)
    
    context = "\n\n".join([doc.page_content for doc in docs])
    
    prompt = f"""
    You are a helpful assistant.

    Answer ONLY from the provided context.
    If the answer is not in the context, say:
    "I don't know based on the provided document."

    Context:
    {context}

    Question:
    {query}
    """
    
    response = llm.invoke(prompt)
    return response.content


# =========================
# MAIN
# =========================
def main():
    # Load PDF
    documents = load_pdf("data/T20_World_Cup_2024_2026_Data.pdf")

    print("Loaded documents:", len(documents))
    print("Sample document content:", documents)
    
    # Chunk
    chunks = chunk_documents(documents)

    print("Number of chunks:", len(chunks))
    print("Sample chunk content:", chunks[0].page_content[:500])
    
    # Embeddings
    embeddings = get_embeddings()
    print("Embeddings model loaded.")
    
    # Vector DB
    vectordb = create_vectorstore(chunks, embeddings)
    print("Vector store created and persisted.")
    
    # Retriever
    retriever = get_retriever(vectordb)
    print("Retriever initialized.")
    
    # LLM
    llm = get_llm()
    print("LLM initialized.")
    
    while True:
        query = input("\nAsk a question (or 'exit'): ")
        
        if query.lower() == "exit":
            break
        
        answer = ask_question(retriever, llm, query)
        print("\nAnswer:", answer)


if __name__ == "__main__":
    main()