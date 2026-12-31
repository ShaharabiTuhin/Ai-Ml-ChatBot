"""Knowledge Base (layer 2 RAG + layer 4 permission) for Ai-Ml-ChatBot.

Admin-uploaded policy/private documents, chunked and searched at answer
time. Pure standard library on purpose: Backend/evals/run_evals.py imports
this module offline (no FastAPI, no API keys) to test auth, chunking,
retrieval ranking and cache invalidation.

Design notes:
  - Permission (layer 4): upload/delete need header X-KB-Admin-Password
    matching env KB_ADMIN_PASSWORD (constant-time compare). If the env var
    is unset, writes are DISABLED — there is never a default password.
    Visitors can only ask questions; document content is never returned
    by the API, only names/status in the list.
  - Retrieval: dependency-free TF-IDF-ish keyword scoring over chunks.
    The existing FAISS index needs embeddings/model downloads and cannot
    be updated at runtime on serverless; keyword scoring always works.
    Chunks are injected as untrusted retrieved context (same prompt-
    injection guard wording as the rest of RAG) with source citation.
  - Storage: SQLite next to the chat-history DB (/tmp on Vercel).
    Serverless filesystems are EPHEMERAL: uploads survive only while the
    instance/storage lasts. Attach a persistent volume/DB for permanence.
"""

import hmac
import logging
import math
import os
import re
import sqlite3
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

MAX_KB_FILE_BYTES = 5 * 1024 * 1024  # 5 MB per document
ALLOWED_KB_EXTENSIONS = {".pdf", ".txt", ".md"}
CHUNK_CHARS = 800
CHUNK_OVERLAP = 120

# ---------------------------------------------------------------------------
# Layer 4: admin permission
# ---------------------------------------------------------------------------

def admin_configured() -> bool:
    return bool(os.getenv("KB_ADMIN_PASSWORD", "").strip())


def check_admin_password(provided: Optional[str]) -> str:
    """Return 'ok', 'denied', or 'disabled' (env unset -> writes off)."""
    expected = os.getenv("KB_ADMIN_PASSWORD", "").strip()
    if not expected:
        return "disabled"
    if not provided:
        return "denied"
    if hmac.compare_digest(provided.strip(), expected):
        return "ok"
    return "denied"


# ---------------------------------------------------------------------------
# Upload validation (extension + cheap content sniff)
# ---------------------------------------------------------------------------

def validate_kb_upload(filename: str, data: bytes) -> Optional[str]:
    """Return an error message, or None if the upload is acceptable."""
    name = (filename or "").strip()
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_KB_EXTENSIONS:
        return "Only PDF, TXT or MD files are allowed in the Knowledge Base."
    if not data:
        return "Uploaded file is empty."
    if len(data) > MAX_KB_FILE_BYTES:
        return "File too large. Maximum Knowledge Base file size is 5MB."
    if ext == ".pdf":
        if not data.lstrip().startswith(b"%PDF"):
            return "File has a .pdf name but is not a PDF."
    else:  # .txt / .md must be readable text, not a renamed binary
        if b"\x00" in data[:8192]:
            return "Text file contains binary data."
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            return "Text file must be UTF-8 encoded."
    return None


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list:
    """Split text into ~size-char chunks on paragraph/sentence boundaries."""
    cleaned = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if not cleaned:
        return []
    if len(cleaned) <= size:
        return [cleaned]

    chunks = []
    start = 0
    while start < len(cleaned):
        end = min(start + size, len(cleaned))
        if end < len(cleaned):
            # Prefer breaking at a paragraph, then sentence, then space.
            window = cleaned[start:end]
            for sep in ("\n\n", ". ", "\n", " "):
                cut = window.rfind(sep)
                if cut > size * 0.5:
                    end = start + cut + len(sep)
                    break
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


# ---------------------------------------------------------------------------
# Keyword retrieval (TF-IDF-ish)
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was",
    "were", "be", "for", "on", "with", "as", "at", "by", "it", "this",
    "that", "what", "which", "who", "when", "where", "how", "why", "do",
    "does", "can", "i", "you", "me", "my", "we", "our", "please", "tell",
    "about", "from", "into", "if", "so", "than", "then", "there", "their",
}


def tokenize(text: str) -> list:
    tokens = re.findall(r"[a-z0-9]+|[\u0980-\u09FF]+", (text or "").lower())
    return [t for t in tokens if len(t) > 2 and t not in _STOPWORDS]


def rank_chunks(query: str, chunks: list, k: int = 4) -> list:
    """Rank (doc_name, chunk_text) pairs for a query.

    Returns [(doc_name, chunk_text, score), ...] best first, score > 0 only.
    TF-IDF: rare query terms matching a chunk count more than common ones.
    """
    query_terms = Counter(tokenize(query))
    if not query_terms or not chunks:
        return []
    chunk_tokens = [Counter(tokenize(text)) for _name, text in chunks]
    doc_freq = Counter()
    for tokens in chunk_tokens:
        for term in set(tokens):
            doc_freq[term] += 1
    total = len(chunks)

    scored = []
    for (name, text), tokens in zip(chunks, chunk_tokens):
        if not tokens:
            continue
        score = 0.0
        length_norm = math.sqrt(sum(tokens.values()))
        for term, q_count in query_terms.items():
            tf = tokens.get(term, 0)
            if not tf:
                continue
            idf = math.log(1 + total / (1 + doc_freq[term]))
            score += q_count * (1 + math.log(tf)) * idf / max(length_norm, 1.0)
        if score > 0:
            scored.append((name, text, round(score, 4)))
    scored.sort(key=lambda item: item[2], reverse=True)
    return scored[:k]


def format_kb_context(results: list) -> str:
    """Format retrieval hits as cited context for the prompt."""
    if not results:
        return ""
    parts = []
    for name, text, _score in results:
        parts.append(f"[Source: {name}]\n{text}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# SQLite store (same writable-location logic as chat history)
# ---------------------------------------------------------------------------

class KBStore:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'indexed'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL REFERENCES kb_documents(id)
                        ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add_document(self, name: str, size_bytes: int, chunks: list) -> dict:
        uploaded_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            cur = conn.execute(
                "INSERT INTO kb_documents (name, size_bytes, chunk_count,"
                " uploaded_at, status) VALUES (?, ?, ?, ?, 'indexed')",
                (name, size_bytes, len(chunks), uploaded_at),
            )
            doc_id = cur.lastrowid
            conn.executemany(
                "INSERT INTO kb_chunks (document_id, chunk_index, content)"
                " VALUES (?, ?, ?)",
                [(doc_id, i, chunk) for i, chunk in enumerate(chunks)],
            )
            conn.commit()
        logger.info("kb document added id=%s name=%r chunks=%d", doc_id, name, len(chunks))
        return {
            "id": doc_id,
            "name": name,
            "size_bytes": size_bytes,
            "chunk_count": len(chunks),
            "uploaded_at": uploaded_at,
            "status": "indexed",
        }

    def list_documents(self) -> list:
        """Names/status only — never document content."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, size_bytes, chunk_count, uploaded_at, status"
                " FROM kb_documents ORDER BY id DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_document(self, doc_id: int) -> bool:
        with self._connect() as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("DELETE FROM kb_chunks WHERE document_id = ?", (doc_id,))
            cur = conn.execute("DELETE FROM kb_documents WHERE id = ?", (doc_id,))
            conn.commit()
            deleted = cur.rowcount > 0
        if deleted:
            logger.info("kb document deleted id=%s", doc_id)
        return deleted

    def search(self, query: str, k: int = 4) -> list:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT d.name AS name, c.content AS content FROM kb_chunks c"
                " JOIN kb_documents d ON d.id = c.document_id"
            ).fetchall()
        chunks = [(row["name"], row["content"]) for row in rows]
        started = time.time()
        results = rank_chunks(query, chunks, k=k)
        if results:
            logger.info(
                "kb retrieval q=%r hits=%d sources=%s ms=%d",
                query[:80], len(results),
                sorted({name for name, _t, _s in results}),
                int((time.time() - started) * 1000),
            )
        return results

    def document_count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM kb_documents").fetchone()
        return int(row["n"])
