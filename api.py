import os
import shutil
from collections import deque

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel

from pdf_loader import load_pdfs
from cleaner import clean_documents
from chunkers.fixed_size_chunking import fixed_chunking
from chunkers.large_chunking import large_chunks
from chunkers.semantic_chunking import semantic_chunking
from embedding import create_embeddings
from vectordb.chroma_db import store_chunks, reset_collection, has_data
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

DEFAULT_STRATEGY = os.getenv("DEFAULT_STRATEGY", "fixed_size_chunking")
MEMORY_TURNS = 3

# Session isolation means every visitor gets their own Chroma collections,
# which are otherwise never cleaned up -- on a memory-constrained free
# instance, that grows unbounded (this is what caused the OOM kill). Cap
# how many sessions' data can exist at once; oldest gets evicted first.
MAX_ACTIVE_SESSIONS = int(os.getenv("MAX_ACTIVE_SESSIONS", "5"))
_active_sessions = deque()  # FIFO, in-memory -- fine to reset on restart


def _collection_name(session_id, strategy):
    """Every Chroma collection is namespaced by session so two visitors'
    documents can never end up in the same vector store."""
    return f"{session_id}__{strategy}"


def _session_data_dir(session_id):
    return os.path.join("data", session_id)


def _evict_session(session_id):
    for strategy in STRATEGIES:
        reset_collection(_collection_name(session_id, strategy))
    session_dir = _session_data_dir(session_id)
    if os.path.isdir(session_dir):
        shutil.rmtree(session_dir, ignore_errors=True)
    db.clear_messages(session_id)


def _touch_session(session_id):
    """Mark this session as active; evict the oldest one if we're now
    over the cap. Call this whenever a session is about to hold new data
    (i.e. on upload) -- not on every query, so an existing conversation
    doesn't count against its own slot repeatedly."""
    if session_id in _active_sessions:
        _active_sessions.remove(session_id)
    _active_sessions.append(session_id)
    while len(_active_sessions) > MAX_ACTIVE_SESSIONS:
        oldest = _active_sessions.popleft()
        _evict_session(oldest)


class QueryRequest(BaseModel):
    session_id: str
    question: str
    collection_name: str = DEFAULT_STRATEGY
    k: int = 3


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


class ProcessResponse(BaseModel):
    indexed: bool
    chunk_counts: dict[str, int]


def _clear_session_data_folder(session_id):
    session_dir = _session_data_dir(session_id)
    if os.path.isdir(session_dir):
        for name in os.listdir(session_dir):
            path = os.path.join(session_dir, name)
            if os.path.isfile(path):
                os.remove(path)


def _build_strategy(session_id, strategy, docs):
    chunk_fn = STRATEGIES[strategy]
    chunks = chunk_fn(docs)
    embeddings = create_embeddings(chunks)
    collection_name = _collection_name(session_id, strategy)
    store_chunks(collection_name, chunks, embeddings, reset=True)
    return len(chunks)


def _load_session_docs(session_id):
    docs = clean_documents(load_pdfs(_session_data_dir(session_id)))
    if not docs:
        raise HTTPException(400, "No documents indexed yet.")
    return docs


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents", response_model=ProcessResponse)
def process_documents(session_id: str = Form(...), files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "Upload at least one PDF.")

    _touch_session(session_id)

    session_dir = _session_data_dir(session_id)
    os.makedirs(session_dir, exist_ok=True)
    _clear_session_data_folder(session_id)

    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            raise HTTPException(400, f"{f.filename} is not a PDF.")
        dest = os.path.join(session_dir, f.filename)
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)

    docs = _load_session_docs(session_id)

    # Reset every strategy collection for THIS session only -- other
    # visitors' collections (different session_id prefix) are untouched.
    for strategy in STRATEGIES:
        reset_collection(_collection_name(session_id, strategy))

    chunk_count = _build_strategy(session_id, DEFAULT_STRATEGY, docs)
    chunk_counts = {DEFAULT_STRATEGY: chunk_count}

    for f in files:
        db.save_document(session_id, f.filename, chunk_counts)

    db.clear_messages(session_id)

    return ProcessResponse(indexed=True, chunk_counts=chunk_counts)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if req.collection_name not in STRATEGIES:
        raise HTTPException(400, f"Unknown collection_name: {req.collection_name}")

    scoped_collection = _collection_name(req.session_id, req.collection_name)

    if not has_data(scoped_collection):
        docs = _load_session_docs(req.session_id)
        _build_strategy(req.session_id, req.collection_name, docs)

    history = db.get_recent_messages(req.session_id, limit=MEMORY_TURNS * 2)

    try:
        answer, chunks = generate_answer(req.question, scoped_collection, req.k, history=history)
    except Exception as e:
        raise HTTPException(500, str(e))

    results = search(req.question, scoped_collection, req.k)
    metadatas = results["metadatas"][0]
    sources = [
        {"page": m.get("page", "?"), "chunk_strategy": m.get("chunk_strategy", "?"), "text": c[:300]}
        for c, m in zip(chunks, metadatas)
    ]

    db.save_message(req.session_id, "user", req.question, collection_name=req.collection_name)
    db.save_message(req.session_id, "assistant", answer, sources=sources, collection_name=req.collection_name)

    return QueryResponse(answer=answer, sources=sources)


@app.get("/history")
def history(session_id: str, limit: int = 50):
    return {"messages": db.get_messages(session_id, limit), "documents": db.get_documents(session_id)}


@app.delete("/history")
def clear_history(session_id: str):
    db.clear_messages(session_id)
    return {"cleared": True}