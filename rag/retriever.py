"""Étape 4 : recherche multimodale par similarité cosinus (texte ou image en requête)."""
from __future__ import annotations

from rag.captioning import caption_image
from rag.db import get_conn, init_db
from rag.embeddings import clip_images, clip_texts, embed_query


def _fetch(sql: str, params: tuple) -> list[tuple]:
    init_db()
    with get_conn() as conn:
        return conn.execute(sql, params).fetchall()


def search_text(query: str, k: int = 5) -> list[dict]:
    """Passages, tableaux et légendes d'images les plus proches de la question."""
    q = embed_query(query)
    rows = _fetch(
        """SELECT t.kind, t.page, t.content, t.image_path, d.filename, 1 - (t.embedding <=> %s) AS score
           FROM text_chunks t JOIN documents d ON d.doc_hash = t.doc_hash
           ORDER BY t.embedding <=> %s LIMIT %s""",
        (q, q, k),
    )
    return [dict(kind=r[0], page=r[1], content=r[2], image_path=r[3], filename=r[4], score=float(r[5])) for r in rows]


def _search_images(vec, k: int) -> list[dict]:
    rows = _fetch(
        """SELECT i.kind, i.page, i.caption, i.image_path, d.filename, 1 - (i.clip_embedding <=> %s) AS score
           FROM images i JOIN documents d ON d.doc_hash = i.doc_hash
           ORDER BY i.clip_embedding <=> %s LIMIT %s""",
        (vec, vec, k),
    )
    return [dict(kind=r[0], page=r[1], content=r[2] or "", image_path=r[3], filename=r[4], score=float(r[5])) for r in rows]


def search_images_by_text(query: str, k: int = 3) -> list[dict]:
    """Texte -> images (espace latent commun CLIP)."""
    return _search_images(clip_texts([query])[0], k)


def search_images_by_image(image_path: str, k: int = 3) -> list[dict]:
    """Image -> images similaires (CLIP)."""
    return _search_images(clip_images([image_path])[0], k)


def multimodal_search(query: str = "", image_path: str = "", k: int = 4) -> dict:
    """Requête texte, image, ou les deux. Les scores CLIP et texte ne sont pas comparables :
    on renvoie donc deux listes séparées."""
    out: dict = {"texts": [], "images": [], "query_image_description": ""}
    if query:
        out["texts"] += search_text(query, k)
        out["images"] += search_images_by_text(query, k)
    if image_path:
        out["images"] += search_images_by_image(image_path, k)
        desc = caption_image(image_path)  # pont image -> texte pour retrouver les procédures
        out["query_image_description"] = desc
        if desc:
            out["texts"] += search_text(desc, k)
    return out
