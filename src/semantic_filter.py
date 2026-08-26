from sentence_transformers import SentenceTransformer, util
from src.config import TOP_K_EVIDENCE
from functools import lru_cache



@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer('all-MiniLM-L6-v2')


def filter_evidence(claim: str, candidates: list[dict], top_k: int = TOP_K_EVIDENCE) -> list[dict]:
    if not candidates:
        return []

    model = get_model()

    # Extract just the text for encoding
    texts = [c['text'] for c in candidates]

    claim_encoded = model.encode(claim, convert_to_tensor=True)
    texts_encoded = model.encode(texts, convert_to_tensor=True)

    scores     = util.cos_sim(claim_encoded, texts_encoded).squeeze()
    top_k      = min(top_k, len(candidates))
    top_indices = scores.argsort(descending=True)[:top_k]

    return [candidates[idx.item()] for idx in top_indices]
    
    