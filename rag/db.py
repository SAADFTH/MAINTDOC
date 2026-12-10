"""Accès PostgreSQL + pgvector."""
import psycopg
from pgvector.psycopg import register_vector

from rag.config import CLIP_DIM, DATABASE_URL, TEXT_EMBED_DIM

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS documents (
    doc_hash   TEXT PRIMARY KEY,              -- SHA-256 du PDF
    filename   TEXT NOT NULL,
    n_pages    INT,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS text_chunks (
    id         BIGSERIAL PRIMARY KEY,
    doc_hash   TEXT REFERENCES documents(doc_hash) ON DELETE CASCADE,
    kind       TEXT NOT NULL,                 -- text | table | image_caption
    page       INT,
    content    TEXT NOT NULL,
    image_path TEXT,                          -- renseigné pour image_caption
    embedding  vector({TEXT_EMBED_DIM})
);

CREATE TABLE IF NOT EXISTS images (
    id             BIGSERIAL PRIMARY KEY,
    doc_hash       TEXT REFERENCES documents(doc_hash) ON DELETE CASCADE,
    page           INT,
    kind           TEXT,                      -- image | page_figure
    image_path     TEXT NOT NULL,
    caption        TEXT,
    clip_embedding vector({CLIP_DIM})
);

CREATE INDEX IF NOT EXISTS text_chunks_emb_idx ON text_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS images_clip_idx ON images USING hnsw (clip_embedding vector_cosine_ops);
"""

_initialized = False


def get_conn() -> psycopg.Connection:
    conn = psycopg.connect(DATABASE_URL, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_db() -> None:
    global _initialized
    if _initialized:
        return
    with get_conn() as conn:
        conn.execute(SCHEMA)
    _initialized = True


def list_documents() -> list[dict]:
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT d.doc_hash, d.filename, d.n_pages,
                      (SELECT count(*) FROM text_chunks t WHERE t.doc_hash = d.doc_hash),
                      (SELECT count(*) FROM images i WHERE i.doc_hash = d.doc_hash)
               FROM documents d ORDER BY d.created_at DESC"""
        ).fetchall()
    return [
        {"doc_hash": r[0], "filename": r[1], "pages": r[2], "chunks": r[3], "images": r[4]}
        for r in rows
    ]
