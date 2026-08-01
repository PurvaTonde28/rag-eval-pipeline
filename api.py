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

# Which strategy gets built immediately on upload -- kept cheap so the
# first chat is fast. The other two are built lazily, on first use (see
# _ensure_built below), so peak memory is bounded to ~1 strategy at a time
# instead of building all 3 eagerly.
DEFAULT_STRATEGY = os.getenv("DEFAULT_STRATEGY", "fixed_size_chunking")


class QueryRequest(BaseModel):
    question: str
    collection_name: str = DEFAULT_STRATEGY
    k: int = 3


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


class ProcessResponse(BaseModel):
    indexed: bool
    chunk_counts: dict[str, int]


def _clear_data_folder():
    """Remove any PDFs left over from a previous upload. Without this,
    load_pdfs() (which globs data/*.pdf) could pull an old document's pages
    into a strategy that gets lazily built later, silently mixing content
    from two different uploads."""
    if os.path.isdir("data"):
        for name in os.listdir("data"):
            path = os.path.join("data", name)
            if os.path.isfile(path):
                os.remove(path)


def _build_strategy(collection_name, docs):
    chunk_fn = STRATEGIES[collection_name]
    chunks = chunk_fn(docs)
    embeddings = create_embeddings(chunks)
    store_chunks(collection_name, chunks, embeddings, reset=True)
    return len(chunks)


def _load_current_docs():
    docs = clean_documents(load_pdfs())
    if not docs:
        raise HTTPException(400, "No documents indexed yet.")
    return docs


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents", response_model=ProcessResponse)
def process_documents(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "Upload at least one PDF.")

    os.makedirs("data", exist_ok=True)
    _clear_data_folder()
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            raise HTTPException(400, f"{f.filename} is not a PDF.")
        dest = os.path.join("data", f.filename)
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)

    docs = _load_current_docs()

    # Reset every collection now -- a strategy not (re)built below is
    # simply EMPTY, never stale data from a previous upload. Cheap: this
    # just drops Chroma metadata, no embedding compute involved.
    for name in STRATEGIES:
        reset_collection(name)

    chunk_count = _build_strategy(DEFAULT_STRATEGY, docs)
    chunk_counts = {DEFAULT_STRATEGY: chunk_count}

    for f in files:
        db.save_document(f.filename, chunk_counts)

    # Reprocessing = fresh start for chat memory too, same reasoning as
    # the collection reset above.
    db.clear_messages()

    return ProcessResponse(indexed=True, chunk_counts=chunk_counts)


MEMORY_TURNS = 3  # last N user+assistant exchanges fed back as context


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if req.collection_name not in STRATEGIES:
        raise HTTPException(400, f"Unknown collection_name: {req.collection_name}")

    if not has_data(req.collection_name):
        # First time this strategy has been selected for the current
        # document set -- build it now. One-time cost per strategy per
        # session, not per query.
        docs = _load_current_docs()
        _build_strategy(req.collection_name, docs)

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