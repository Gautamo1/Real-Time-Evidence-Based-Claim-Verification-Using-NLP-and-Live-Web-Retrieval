"""Evidence ranking by semantic similarity (Sentence-BERT embeddings).

Uses numpy for cosine similarity so a single candidate (and small candidate
lists) rank correctly; the previous ``torch.squeeze()`` collapsed a one-item
score matrix to a 0-d tensor. Sentence-transformers is imported lazily so the
ranking helper can be unit-tested without the ML stack.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.config import TOP_K_EVIDENCE

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def rank_by_similarity(claim_vec, text_vecs, top_k: int = TOP_K_EVIDENCE) -> list[int]:
    """Return indices of the ``top_k`` most cosine-similar texts (descending)."""
    claim = np.asarray(claim_vec, dtype=float).reshape(-1)
    texts = np.asarray(text_vecs, dtype=float)
    if texts.size == 0 or top_k <= 0:
        return []
    if texts.ndim == 1:
        texts = texts.reshape(1, -1)

    claim_norm = np.linalg.norm(claim)
    text_norms = np.linalg.norm(texts, axis=1)
    denom = claim_norm * text_norms
    denom = np.where(denom == 0, 1.0, denom)
    scores = (texts @ claim) / denom
    order = np.argsort(-scores, kind="stable")[: min(top_k, len(scores))]
    return [int(i) for i in order]


def filter_evidence(claim: str, candidates: list[dict], top_k: int = TOP_K_EVIDENCE) -> list[dict]:
    if not candidates or top_k <= 0:
        return []

    model = get_model()
    claim_vec = model.encode(claim, convert_to_numpy=True)
    text_vecs = model.encode([c["text"] for c in candidates], convert_to_numpy=True)
    indices = rank_by_similarity(claim_vec, text_vecs, top_k)
    return [candidates[i] for i in indices]
