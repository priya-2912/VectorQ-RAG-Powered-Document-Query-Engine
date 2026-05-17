import os
import logging
from typing import Dict
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import chromadb
from groq import Groq

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RAG-Agent")

app = FastAPI(title="Enterprise Document AI Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. ROOT ROUTE
@app.get("/")
async def read_root():
    return {
        "status": "online",
        "message": "Enterprise Document AI Agent Backend is running. Go to /docs to test endpoints."
    }

# 2. INGESTION ENDPOINT
@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)) -> Dict:
    temp_path = f"temp_{file.filename}"
    try:
        logger.info(f"Receiving file: {file.filename}")
        with open(temp_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        logger.info("Parsing PDF content...")
        loader = PyPDFLoader(temp_path)
        documents = loader.load()

        if not documents:
            raise HTTPException(status_code=400, detail="PDF appears to be empty or image-based. No text could be extracted.")

        logger.info("Splitting text into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(documents)
        logger.info(f"Total chunks created: {len(chunks)}")

        if not chunks:
            raise HTTPException(status_code=400, detail="Document was loaded but no text chunks could be created.")

        logger.info("Connecting to local vector database...")
        chroma_client = chromadb.PersistentClient(path="./chroma_db")

        # Clear old collection before ingesting new document
        try:
            chroma_client.delete_collection(name="enterprise_docs")
            logger.info("Previous collection cleared.")
        except Exception:
            pass

        collection = chroma_client.create_collection(name="enterprise_docs")

        string_chunks = [str(doc.page_content) for doc in chunks]
        chunk_ids = [f"id_{i}_{file.filename}" for i in range(len(chunks))]

        collection.add(documents=string_chunks, ids=chunk_ids)
        logger.info(f"Successfully indexed {len(chunks)} chunks.")

        try:
            os.remove(temp_path)
            logger.info("Temporary storage buffers cleared successfully.")
        except OSError as os_err:
            logger.warning(f"Windows held a temporary lock on the file, skipped deletion: {os_err}")

        return {
            "status": "success",
            "message": f"Document '{file.filename}' ingested successfully",
            "total_chunks_indexed": len(chunks)
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ingestion lifecycle failed. Root cause: {str(e)}", exc_info=True)
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass
        raise HTTPException(status_code=500, detail=f"Ingestion Engine Error: {str(e)}")

# 3. QUERY ENDPOINT
@app.post("/query")
async def query_document(question: str = Form(...)) -> Dict:
    try:
        logger.info(f"Processing query: '{question}'")
        chroma_client = chromadb.PersistentClient(path="./chroma_db")
        collection = chroma_client.get_or_create_collection(name="enterprise_docs")

        results = collection.query(query_texts=[question], n_results=3)

        if not results or not results['documents'] or len(results['documents'][0]) == 0:
            return {"status": "success", "answer": "No relevant context found in database."}

        context_text = " ".join(results['documents'][0])

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable is completely missing.")

        client = Groq(api_key=api_key)

        prompt = f"""
        You are an expert enterprise virtual assistant. Answer the user's question using ONLY the provided document context below. 
        If the answer cannot be derived from the context, respond with "I cannot find the answer within the uploaded documents."
    
        Context:
        {context_text}

        User Question: {question}
        Answer:
        """

        logger.info("Forwarding contextual prompt payload to Groq API...")
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )

        answer = response.choices[0].message.content

        return {
            "status": "success",
            "answer": answer,
            "context_segments_used": len(results['documents'][0])
        }

    except Exception as e:
        logger.error(f"Query sequence failed. Root cause: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query Engine Error: {str(e)}")

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)