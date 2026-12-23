"""Claim verification pipeline: retrieve -> semantic filter -> NLI classify."""
from __future__ import annotations

from src.nli_model import get_model_name, predict
from src.retriever import retrieve_evidence
from src.semantic_filter import filter_evidence

MAX_CLAIM_LENGTH = 1000


def validate_claim(claim: str) -> str:
    """Normalize whitespace and reject empty or over-long claims."""
    if not isinstance(claim, str):
        raise ValueError("Claim must be a string.")
    cleaned = " ".join(claim.split())
    if not cleaned:
        raise ValueError("Claim must not be empty.")
    if len(cleaned) > MAX_CLAIM_LENGTH:
        raise ValueError(f"Claim must be at most {MAX_CLAIM_LENGTH} characters.")
    return cleaned


def verify_claim(claim: str) -> dict:
    """Verify a claim against live web/Wikipedia evidence.

    Requires a fine-tuned NLI checkpoint (see ``src/nli_model.py``); a missing
    checkpoint raises ``MissingTrainedModelError`` before any network calls.
    """
    cleaned = validate_claim(claim)
    # Resolve the model up front so a missing checkpoint fails fast (no search calls).
    model_name = get_model_name()

    candidates = retrieve_evidence(cleaned)
    top_evidence = filter_evidence(cleaned, candidates)
    prediction, confidence = predict(cleaned, top_evidence)

    return {
        "claim": cleaned,
        "verdict": prediction,
        "confidence": confidence,
        "evidence": [e.get("text", "") for e in top_evidence],
        "sources": [
            {
                "title": e.get("title", ""),
                "url": e.get("url", ""),
                "source": e.get("source", ""),
            }
            for e in top_evidence
        ],
        "model_used": model_name,
    }
