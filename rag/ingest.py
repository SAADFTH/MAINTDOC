"""Étapes 1-3 : extraction (texte, tableaux, images) -> embeddings -> PGVector.

- LlamaIndex : découpage du texte en chunks (SentenceSplitter) avec métadonnée de page.
- PyMuPDF   : tableaux et images (le lecteur PDF par défaut de LlamaIndex ne lit que le texte).
- Les figures vectorielles (cas de « Attention is all you need ») ne sont pas des images
  intégrées : on rend alors la page en PNG pour pouvoir l'indexer avec CLIP.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import fitz  # PyMuPDF
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter

from rag.captioning import caption_image
from rag.config import (
    CHUNK_OVERLAP, CHUNK_SIZE, IMAGES_DIR, MIN_IMAGE_SIZE, PAGE_RENDER_DPI,
    VECTOR_DRAWINGS_THRESHOLD,
)
from rag.db import get_conn, init_db
from rag.embeddings import clip_images, embed_passages


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ingest_pdf(pdf_path: str | Path, force: bool = False,
               progress: Callable[[str], None] | None = None) -> dict:
    log = progress or (lambda msg: None)
    pdf_path = Path(pdf_path)
    init_db()

    doc_hash = file_sha256(pdf_path)
    with get_conn() as conn:
        exists = conn.execute("SELECT 1 FROM documents WHERE doc_hash=%s", (doc_hash,)).fetchone()
        if exists and not force:
            log("Document déjà indexé (même SHA-256) : rien à faire.")
            return {"status": "already_indexed", "doc_hash": doc_hash}
        if exists:
            conn.execute("DELETE FROM documents WHERE doc_hash=%s", (doc_hash,))

    pdf = fitz.open(pdf_path)
    img_dir = IMAGES_DIR / doc_hash[:10]
    img_dir.mkdir(parents=True, exist_ok=True)

    llama_docs: list[Document] = []
    text_items: list[tuple[str, int, str, str | None]] = []   # (kind, page, content, image_path)
    image_items: list[tuple[int, str, str]] = []              # (page, path, kind)
    seen_xref: set[int] = set()

    # ---------- 1. Extraction ----------
    for pno in range(len(pdf)):
        page, page_no = pdf[pno], pno + 1
        log(f"Extraction page {page_no}/{len(pdf)}")

        text = page.get_text("text").strip()
        if text:
            llama_docs.append(Document(text=text, metadata={"page": page_no}))

        try:  # tableaux
            for tab in page.find_tables().tables:
                md = tab.to_markdown()
                if md and md.strip():
                    text_items.append(("table", page_no, md.strip(), None))
        except Exception as exc:
            log(f"  tableaux ignorés (page {page_no}) : {exc}")

        raster_found = False
        for img in page.get_images(full=True):  # images raster intégrées
            xref = img[0]
            if xref in seen_xref:
                continue
            seen_xref.add(xref)
            try:
                pix = fitz.Pixmap(pdf, xref)
                if pix.width < MIN_IMAGE_SIZE or pix.height < MIN_IMAGE_SIZE:
                    continue
                if pix.n - pix.alpha >= 4:  # CMYK -> RGB
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                out = img_dir / f"p{page_no}_x{xref}.png"
                pix.save(out)
                image_items.append((page_no, str(out), "image"))
                raster_found = True
            except Exception as exc:
                log(f"  image {xref} ignorée : {exc}")

        if not raster_found and len(page.get_drawings()) >= VECTOR_DRAWINGS_THRESHOLD:
            out = img_dir / f"p{page_no}_page.png"  # figure vectorielle -> rendu de la page
            page.get_pixmap(dpi=PAGE_RENDER_DPI).save(out)
            image_items.append((page_no, str(out), "page_figure"))

    # ---------- 2. Chunking (LlamaIndex) ----------
    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    for node in splitter.get_nodes_from_documents(llama_docs):
        text_items.append(("text", node.metadata.get("page"), node.get_content(metadata_mode="none"), None))
    log(f"{len(text_items)} fragments texte/tableaux, {len(image_items)} images/figures")

    # ---------- 3. Légendes des images ----------
    captions: list[str] = []
    for i, (page_no, path, _) in enumerate(image_items, 1):
        log(f"Description de l'image {i}/{len(image_items)} (page {page_no})")
        captions.append(caption_image(path))
    for (page_no, path, _), cap in zip(image_items, captions):
        if cap:
            text_items.append(("image_caption", page_no, cap, path))

    # ---------- 4. Embeddings ----------
    log("Embeddings texte…")
    text_vecs = embed_passages([t[2] for t in text_items])
    log("Embeddings CLIP des images…")
    img_vecs = clip_images([p for _, p, _ in image_items])

    # ---------- 5. Insertion atomique dans PGVector ----------
    log("Insertion dans PGVector…")
    with get_conn() as conn, conn.transaction():
        conn.execute(
            "INSERT INTO documents (doc_hash, filename, n_pages) VALUES (%s,%s,%s)",
            (doc_hash, pdf_path.name, len(pdf)),
        )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO text_chunks (doc_hash, kind, page, content, image_path, embedding) "
                "VALUES (%s,%s,%s,%s,%s,%s)",
                [(doc_hash, k, p, c, ip, text_vecs[i]) for i, (k, p, c, ip) in enumerate(text_items)],
            )
            cur.executemany(
                "INSERT INTO images (doc_hash, page, kind, image_path, caption, clip_embedding) "
                "VALUES (%s,%s,%s,%s,%s,%s)",
                [(doc_hash, pg, kd, path, captions[i] or None, img_vecs[i])
                 for i, (pg, path, kd) in enumerate(image_items)],
            )
    stats = {"status": "indexed", "doc_hash": doc_hash, "pages": len(pdf),
             "chunks": len(text_items), "images": len(image_items)}
    log(f"Terminé : {stats}")
    return stats
