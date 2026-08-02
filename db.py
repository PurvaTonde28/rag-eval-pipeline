import sqlite3
import json
from contextlib import contextmanager
from datetime import datetime, timezone

DB_PATH = "chat.db"


@contextmanager
def get_connection():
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
                session_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                chunk_counts TEXT NOT NULL,
                processed_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT,
                collection_name TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_session ON documents(session_id)")


def _now():
    return datetime.now(timezone.utc).isoformat()


# --- documents ---

def save_document(session_id, filename, chunk_counts: dict):
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO documents (session_id, filename, chunk_counts, processed_at) VALUES (?, ?, ?, ?)",
            (session_id, filename, json.dumps(chunk_counts), _now()),
        )


def get_documents(session_id, limit=20):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT filename, chunk_counts, processed_at FROM documents "
            "WHERE session_id = ? ORDER BY id DESC LIMIT ?", (session_id, limit)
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

def save_message(session_id, role, content, sources=None, collection_name=None):
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, sources, collection_name, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, role, content, json.dumps(sources) if sources else None, collection_name, _now()),
        )


def get_messages(session_id, limit=50):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT role, content, sources, collection_name, created_at FROM messages "
            "WHERE session_id = ? ORDER BY id ASC LIMIT ?", (session_id, limit)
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


def get_recent_messages(session_id, limit=6):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? "
            "ORDER BY id DESC LIMIT ?", (session_id, limit)
        ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def clear_messages(session_id):
    with get_connection() as conn:
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))