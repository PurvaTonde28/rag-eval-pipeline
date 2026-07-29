import os
import shutil

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from pdf_loader import load_pdfs
from cleaner import clean_documents
from chunkers.fixed_size_chunking import fixed_chunking
from chunkers.large_chunking import large_chunks
from chunkers.semantic_chunking import semantic_chunking
from embedding import create_embeddings
from vectordb.chroma_db import store_chunks
from retriever import search
from generator import generate_answer
import db

db.init_db()

app = FastAPI(title="RAG Pipeline API")

STRATEGIES = {
    "fixed_size_chunking": fixed_chunking,
    "large_chunking": large_chunks,
    "semantic_chunking": semantic_chunking,
}


class QueryRequest(BaseModel):
    question: str
    collection_name: str = "fixed_size_chunking"
    k: int = 3


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


class ProcessResponse(BaseModel):
    indexed: bool
    chunk_counts: dict[str, int]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents", response_model=ProcessResponse)
def process_documents(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "Upload at least one PDF.")

    os.makedirs("data", exist_ok=True)
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            raise HTTPException(400, f"{f.filename} is not a PDF.")
        dest = os.path.join("data", f.filename)
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)

    docs = load_pdfs()
    docs = clean_documents(docs)
    if not docs:
        raise HTTPException(400, "No text extracted from uploaded PDF(s).")

    chunk_counts = {}
    for collection_name, chunk_fn in STRATEGIES.items():
        chunks = chunk_fn(docs)
        embeddings = create_embeddings(chunks)
        store_chunks(collection_name, chunks, embeddings, reset=True)
        chunk_counts[collection_name] = len(chunks)

    for f in files:
        db.save_document(f.filename, chunk_counts)

    # Reprocessing = fresh start. Without this, get_recent_messages() would
    # feed the new document's answers a memory of the OLD document -- the
    # vector collections just got reset above, but chat.db wouldn't be.
    db.clear_messages()

    return ProcessResponse(indexed=True, chunk_counts=chunk_counts)


MEMORY_TURNS = 3  # last N user+assistant exchanges fed back as context


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if req.collection_name not in STRATEGIES:
        raise HTTPException(400, f"Unknown collection_name: {req.collection_name}")

    # Fetch BEFORE saving this turn -- otherwise the current question would
    # appear inside its own history.
    history = db.get_recent_messages(limit=MEMORY_TURNS * 2)

    try:
        answer, chunks = generate_answer(req.question, req.collection_name, req.k, history=history)
    except Exception as e:
        raise HTTPException(500, str(e))

    results = search(req.question, req.collection_name, req.k)
    metadatas = results["metadatas"][0]
    sources = [
        {"page": m.get("page", "?"), "chunk_strategy": m.get("chunk_strategy", "?"), "text": c[:300]}
        for c, m in zip(chunks, metadatas)
    ]

    db.save_message("user", req.question, collection_name=req.collection_name)
    db.save_message("assistant", answer, sources=sources, collection_name=req.collection_name)

    return QueryResponse(answer=answer, sources=sources)


@app.get("/history")
def history(limit: int = 50):
    return {"messages": db.get_messages(limit), "documents": db.get_documents()}


@app.delete("/history")
def clear_history():
    db.clear_messages()
    return {"cleared": True}