# VectorQ — RAG-Powered Document Query Engine

> Upload any PDF. Ask anything. Get intelligent, context-grounded answers powered by LLaMA 3.3 70B.

---

## What is VectorQ?

VectorQ is a Retrieval-Augmented Generation (RAG) pipeline that lets you query the contents of any PDF document using natural language. Instead of reading through pages manually, you upload a document and ask questions — VectorQ finds the relevant sections and generates precise answers using a large language model.

---

## Demo

```
POST /ingest  →  Upload PDF  →  21 chunks indexed ✓
POST /query   →  "What are the key findings?"  →  AI answer in < 2s
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI (Python) |
| PDF Parsing | LangChain + PyPDFLoader |
| Text Chunking | RecursiveCharacterTextSplitter |
| Vector Database | ChromaDB (local persistent) |
| LLM | LLaMA 3.3 70B via Groq API |
| Frontend | Vanilla HTML / CSS / JS |

---

## Features

- **PDF Ingestion** — Upload any text-based PDF and have it automatically parsed, chunked, and indexed into a local vector database
- **Semantic Search** — ChromaDB retrieves the most relevant document chunks for each query
- **AI-Powered Answers** — LLaMA 3.3 70B generates accurate, context-grounded responses — it will not hallucinate answers outside the document
- **Session Reset** — Ingesting a new PDF automatically clears the previous document from the database
- **Clean UI** — Drag-and-drop file upload, live progress bar, query history, and backend status indicator

---

## Project Structure

```
vectorq/
├── main.py          # FastAPI backend — ingest + query endpoints
├── index.html       # Frontend UI
├── chroma_db/       # Local vector database (auto-created)
├── requirements.txt
└── README.md
```

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/priya-2912/VectorQ-RAG-Powered-Document-Query-Engine.git
cd vectorq
```

### 2. Create and activate a virtual environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Mac/Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install fastapi uvicorn langchain langchain-community langchain-text-splitters pypdf chromadb groq python-multipart
```

### 4. Set your Groq API key
```bash
# Windows
set GROQ_API_KEY=your-api-key-here

# Mac/Linux
export GROQ_API_KEY=your-api-key-here
```
Get a free API key at [console.groq.com](https://console.groq.com)

### 5. Start the backend
```bash
python main.py
```
Server runs at `http://127.0.0.1:8000`

### 6. Open the frontend
Open `index.html` directly in your browser — no server needed.

---

## API Endpoints

### `GET /`
Health check — returns backend status.

### `POST /ingest`
Upload a PDF document for indexing.

| Parameter | Type | Description |
|---|---|---|
| `file` | `UploadFile` | PDF file to ingest |

**Response:**
```json
{
  "status": "success",
  "message": "Document 'sample.pdf' ingested successfully",
  "total_chunks_indexed": 21
}
```

### `POST /query`
Ask a question against the indexed document.

| Parameter | Type | Description |
|---|---|---|
| `question` | `string` | Natural language question |

**Response:**
```json
{
  "status": "success",
  "answer": "According to the document...",
  "context_segments_used": 3
}
```

---

## How It Works

```
PDF Upload
    ↓
PyPDFLoader extracts raw text
    ↓
RecursiveCharacterTextSplitter splits into 500-token chunks
    ↓
ChromaDB stores and indexes chunks as vectors
    ↓
User submits a query
    ↓
ChromaDB retrieves top 3 semantically similar chunks
    ↓
Chunks + question sent to LLaMA 3.3 70B via Groq
    ↓
Grounded answer returned to user
```

---

## Limitations

- Only works with text-based PDFs — scanned or handwritten documents are not supported
- Diagrams, charts, and images inside PDFs are not processed
- Only one document can be active at a time — ingesting a new PDF replaces the previous one

---

## License

MIT License — free to use, modify, and distribute.

---

*Built with FastAPI, LangChain, ChromaDB, and Groq.*
