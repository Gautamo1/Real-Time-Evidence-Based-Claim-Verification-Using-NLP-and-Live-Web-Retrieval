from sentence_transformers import SentenceTransformer, util
from src.config import TOP_K_EVIDENCE
from functools import lru_cache



@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer('all-MiniLM-L6-v2')


def filter_evidence(claim: str, candidates: list[str], top_k: int = TOP_K_EVIDENCE) -> list[str]:
    if not candidates:
        return []

    model = get_model()

    claim_encoded = model.encode(claim, convert_to_tensor=True)
    candidates_encoded = model.encode(candidates, convert_to_tensor=True)

    results = util.cos_sim(claim_encoded, candidates_encoded)
    scores = results.squeeze()
    indices = scores.argsort(descending=True)
    top_k = min(top_k, len(candidates))
    top_indices = indices[:top_k]

    return [candidates[idx.item()] for idx in top_indices]

    
    