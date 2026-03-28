import streamlit as st
import os
import uuid

from rag_pipeline import (
    load_pdf,
    chunk_documents,
    get_embeddings,
    create_vectorstore,
    get_retriever,
    get_llm,
)

# ---------------- FOLDER SAFETY ----------------
os.makedirs("data", exist_ok=True)
os.makedirs("vectorstore", exist_ok=True)

# ---------------- CONFIG ----------------
st.set_page_config(page_title="RAG Chatbot", layout="wide")
st.title("📄 RAG PDF Chatbot")

# ---------------- SESSION ----------------
if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "llm" not in st.session_state:
    st.session_state.llm = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("Upload PDF")

    uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

    if uploaded_file is not None:
        # 🔑 UNIQUE FILE ID
        file_id = str(uuid.uuid4())

        file_path = f"data/{file_id}.pdf"
        persist_dir = f"vectorstore/{file_id}"

        # Save PDF
        with open(file_path, "wb") as f:
            f.write(uploaded_file.read())

        st.success("PDF uploaded!")

        with st.spinner("Processing..."):
            # Pipeline
            documents = load_pdf(file_path)
            chunks = chunk_documents(documents)
            embeddings = get_embeddings()

            vectorstore = create_vectorstore(
                chunks, embeddings, persist_dir
            )

            retriever = get_retriever(vectorstore)
            llm = get_llm()

            # Save in session
            st.session_state.retriever = retriever
            st.session_state.llm = llm

        st.success("Ready to chat!")

# ---------------- CHAT ----------------
query = st.chat_input("Ask something about your PDF...")

if query and st.session_state.retriever:
    st.session_state.chat_history.append(("user", query))

    with st.spinner("Thinking..."):
        docs = st.session_state.retriever.invoke(query)

        context = "\n\n".join([doc.page_content for doc in docs])

        prompt = f"""
        You are a helpful assistant.

        Answer ONLY from the provided context.
        If not found, say:
        "I don't know based on the provided document."

        Context:
        {context}

        Question:
        {query}
        """

        response = st.session_state.llm.invoke(prompt)
        answer = response.content

    st.session_state.chat_history.append(("assistant", answer))

# ---------------- DISPLAY ----------------
for role, message in st.session_state.chat_history:
    st.chat_message(role).write(message)

# ---------------- SOURCES ----------------
if st.session_state.retriever and query:
    with st.expander("📚 Sources"):
        docs = st.session_state.retriever.invoke(query)
        for i, doc in enumerate(docs):
            st.write(f"Chunk {i+1}:")
            st.write(doc.page_content[:300] + "...")
            st.write("---")