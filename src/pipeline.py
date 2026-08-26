from src.retriever import retrieve_evidence
from src.semantic_filter import filter_evidence
from src.nli_model import predict

def verify_claim(claim: str, use_baseline: bool = False) -> dict:
    candidates      = retrieve_evidence(claim)
    top_evidence    = filter_evidence(claim, candidates)

    prediction, confidence = predict(claim, top_evidence)

    return {
        "claim":       claim,
        "verdict":     prediction,
        "confidence":  confidence,
        "evidence":    [e['text']   for e in top_evidence],
        "sources": [
            {
                "title":  e.get('title', ''),
                "url":    e.get('url', ''),
                "source": e.get('source', '')
            }
            for e in top_evidence
        ],
        "model_used": "baseline" if use_baseline else "transformer"
    }