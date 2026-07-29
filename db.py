import sqlite3
import json
from contextlib import contextmanager
from datetime import datetime, timezone

DB_PATH = "chat.db"


@contextmanager
def get_connection():
    """One short-lived connection per call -- simplest safe pattern for
    SQLite under FastAPI's threaded request handling, avoids sharing a
    single connection across threads."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                chunk_counts TEXT NOT NULL,   -- JSON: {"fixed_size_chunking": 42, ...}
                processed_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,           -- 'user' or 'assistant'
                content TEXT NOT NULL,
                sources TEXT,                 -- JSON list, NULL for user messages
                collection_name TEXT,
                created_at TEXT NOT NULL
            )
        """)


def _now():
    return datetime.now(timezone.utc).isoformat()


# --- documents ---

def save_document(filename, chunk_counts: dict):
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO documents (filename, chunk_counts, processed_at) VALUES (?, ?, ?)",
            (filename, json.dumps(chunk_counts), _now()),
        )


def get_documents(limit=20):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT filename, chunk_counts, processed_at FROM documents "
            "ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            {
                "filename": r["filename"],
                "chunk_counts": json.loads(r["chunk_counts"]),
                "processed_at": r["processed_at"],
            }
            for r in rows
        ]


# --- messages ---

def save_message(role, content, sources=None, collection_name=None):
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO messages (role, content, sources, collection_name, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (role, content, json.dumps(sources) if sources else None, collection_name, _now()),
        )


def get_messages(limit=50):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT role, content, sources, collection_name, created_at FROM messages "
            "ORDER BY id ASC LIMIT ?", (limit,)
        ).fetchall()
        return [
            {
                "role": r["role"],
                "content": r["content"],
                "sources": json.loads(r["sources"]) if r["sources"] else [],
                "collection_name": r["collection_name"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]


def get_recent_messages(limit=6):
    """Most recent `limit` messages, oldest-first -- for feeding
    conversational context into the generator. Deliberately separate from
    get_messages(), which returns the first N rows overall (wrong end for
    this purpose) and is used for repopulating the UI on refresh instead."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def clear_messages():
    with get_connection() as conn:
        conn.execute("DELETE FROM messages")