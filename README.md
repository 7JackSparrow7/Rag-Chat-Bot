# RAG PDF Chatbot

Production-ready Retrieval-Augmented Generation (RAG) chatbot built with **FastAPI**, **Streamlit**, **Gemini 2.5 Flash**, **ChromaDB**, and **Sentence Transformers**. Upload your own documents and ask natural language questions with context-aware responses.

---

# Features

*  Upload and index **PDF, DOCX, TXT, and Markdown** documents
*  AI-powered responses using **Gemini 2.5 Flash**
*  Semantic document retrieval using **ChromaDB**
*  Embeddings generated with **all-MiniLM-L6-v2**
*  Interactive Streamlit chat interface
*  Persistent vector database
*  FastAPI backend with REST APIs
*  Optional website URL ingestion
*  Real-time document indexing and retrieval
*  Environment variable support with `.env`

---

# 📂 Project Structure

```text
RAG-Chat-Bot/
│
├── api.py
├── app.py
├── main.py
├── requirements.txt
├── .env
├── upload/
├── rag_db/
│
└── src/
    ├── config.py
    ├── llm_client.py
    ├── rag_engine.py
    ├── chroma_db.py
    ├── embedding.py
    ├── document_loader.py
    ├── text_splitter.py
    └── prompt.py
```

---

# ⚙️ Setup

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
CHROMA_PATH=rag_db
UPLOAD_PATH=upload
```

Start the FastAPI backend:

```bash
uvicorn api:app --reload
```

Start the Streamlit frontend:

```bash
streamlit run app.py
```

Open your browser:

```
http://localhost:8501
```

---

# 📄 Supported Documents

The chatbot currently supports:

* PDF
* DOCX
* TXT
* Markdown (.md)

Uploaded documents are automatically:

1. Loaded
2. Split into chunks
3. Embedded
4. Stored in ChromaDB
5. Available for semantic search

---

# 🔌 API Endpoints

## Health Check

```
GET /health
```

Returns backend status.

---

## Upload Document

```
POST /upload
```

Uploads and indexes a document.

---

## Chat

```
POST /chat
```

### Request

```json
{
  "query": "Explain Retrieval-Augmented Generation."
}
```

### Response

```json
{
  "answer": "Retrieval-Augmented Generation (RAG) combines semantic retrieval with large language models...",
  "sources": [
    "AI_Notes.pdf"
  ]
}
```

---

## Reset Database

```
DELETE /reset
```

Removes all indexed documents from the vector database.

---

# 📚 Document Ingestion Pipeline

The ingestion workflow:

1. Upload document
2. Extract text
3. Split into overlapping chunks
4. Generate embeddings using `all-MiniLM-L6-v2`
5. Store vectors in ChromaDB
6. Persist database locally
7. Retrieve relevant chunks during chat

---


---

# Technologies Used

| Component       | Technology            |
| --------------- | --------------------- |
| Backend         | FastAPI               |
| Frontend        | Streamlit             |
| LLM             | Gemini 2.5 Flash      |
| Embeddings      | Sentence Transformers |
| Vector Database | ChromaDB              |
| Language        | Python                |

---

# Performance Recommendations

* Load the embedding model only once during startup.
* Keep ChromaDB persistent for faster retrieval.
* Use chunk overlap (100–150 tokens) for improved context.
* Reuse the Gemini client instead of recreating it.
* Cache frequent queries where appropriate.
* Batch document embedding during ingestion.
* Use asynchronous FastAPI endpoints for better scalability.

---

# Environment Variables

Example `.env`

```env
GEMINI_API_KEY=YOUR_API_KEY
CHROMA_PATH=rag_db
UPLOAD_PATH=upload
```

---

#  Future Improvements

* Multi-document collections
* Conversation memory
* Streaming responses
* Website crawling and ingestion
* Hybrid search (BM25 + Vector Search)
* User authentication
* Docker support
* Cloud deployment (AWS, Azure, Render, Railway)
* Admin dashboard
* Response citations with page numbers

---

