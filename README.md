# 📄 RAG PDF Chatbot

A **Retrieval-Augmented Generation (RAG)** based chatbot that allows users to upload PDFs and ask questions based on their content.

---

## 🚀 Features

* 📂 Upload any PDF
* 🔍 Semantic search using embeddings
* 🧠 Context-aware answers using LLM
* 💬 Chat interface with Streamlit
* 📚 Source-based answers (no hallucination)
* ⚡ Dynamic vector database per document

---

## 🧠 How It Works

1. Upload PDF
2. Extract & chunk text
3. Convert chunks → embeddings
4. Store in ChromaDB
5. Retrieve relevant chunks
6. Generate answer using LLM

---

## 🧰 Tech Stack

* **Python**
* **LangChain**
* **OpenRouter (LLM + Embeddings)**
* **chromaDB (Vector Database)**
* **Streamlit (UI)**

---

## 💡 Why This Project?

Traditional LLMs rely only on pre-trained knowledge and may produce incorrect or outdated information.

This RAG-based system:

* Grounds responses in real data
* Improves factual accuracy
* Enables document-based Q&A systems

---

## ⚙️ Setup

```bash
git clone <your-repo-link>
cd rag-chatbot

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create `.env` file:

```env
OPENROUTER_API_KEY=your_api_key
```

---

## ▶️ Run App

```bash
streamlit run app.py
```

---

## 🎯 Key Highlights

* Each uploaded PDF is stored with a unique ID
* Separate vector DB per document (no data mixing)
* Prompt engineering to reduce hallucination
* Modular pipeline design

---

## 🚀 Future Improvements

* Chat memory
* Multi-document support
* Web scraping integration
* Reranking for better retrieval

---