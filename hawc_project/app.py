"""
app.py
FastAPI backend exposing the RAG pipeline: document ingestion,
question answering endpoints with memory, and memory management.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

import rag

app = FastAPI(title="HAWC AI Chemistry Tutor")


class AskRequest(BaseModel):
    session_id: str
    question: str


class ClearMemoryRequest(BaseModel):
    session_id: str


@app.get("/")
def root():
    """Health check endpoint."""
    return {"status": "Backend Running"}


@app.post("/ingest")
def ingest():
    """Read every document in data/, chunk it, embed it and store it in
    ChromaDB. Returns the number of chunks stored."""
    try:
        num_chunks = rag.ingest_documents()
        return {"status": "success", "chunks_stored": num_chunks}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")


@app.post("/ask")
def ask(request: AskRequest):
    """Answer a chemistry question using only the ingested documents."""
    try:
        result = rag.ask(request.session_id, request.question)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except EnvironmentError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to answer question: {e}")


@app.post("/clear_memory")
def clear_memory(request: ClearMemoryRequest):
    """Clear conversation memory for a specific session."""
    rag.clear_session_memory(request.session_id)
    return {"status": "success", "message": f"Memory cleared for session {request.session_id}"}
