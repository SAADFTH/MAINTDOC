"""Embeddings texte (open source) et CLIP (images + texte), vecteurs normalisés."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image

from rag.config import CLIP_DIM, CLIP_MODEL, CLIP_PRETRAINED, TEXT_EMBED_MODEL

_E5 = "e5" in TEXT_EMBED_MODEL.lower()  # les modèles E5 attendent des préfixes


def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------- Texte ----------
@lru_cache(maxsize=1)
def _text_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(TEXT_EMBED_MODEL, device=_device())


def embed_passages(texts: list[str], batch_size: int = 16) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    if _E5:
        texts = [f"passage: {t}" for t in texts]
    vecs = _text_model().encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
    )
    return vecs.astype(np.float32)


def embed_query(query: str) -> np.ndarray:
    if _E5:
        query = f"query: {query}"
    return _text_model().encode([query], normalize_embeddings=True)[0].astype(np.float32)


# ---------- CLIP ----------
@lru_cache(maxsize=1)
def _clip():
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_MODEL, pretrained=CLIP_PRETRAINED)
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
    return model.to(_device()).eval(), preprocess, tokenizer


def _normalize(x):
    return x / x.norm(dim=-1, keepdim=True)


def clip_images(paths: list[str], batch_size: int = 16) -> np.ndarray:
    import torch
    if not paths:
        return np.zeros((0, CLIP_DIM), dtype=np.float32)
    model, preprocess, _ = _clip()
    out = []
    for i in range(0, len(paths), batch_size):
        batch = torch.stack(
            [preprocess(Image.open(p).convert("RGB")) for p in paths[i : i + batch_size]]
        ).to(_device())
        with torch.no_grad():
            out.append(_normalize(model.encode_image(batch)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def clip_texts(texts: list[str]) -> np.ndarray:
    import torch
    model, _, tokenizer = _clip()
    tokens = tokenizer(texts).to(_device())
    with torch.no_grad():
        feats = _normalize(model.encode_text(tokens))
    return feats.cpu().numpy().astype(np.float32)
