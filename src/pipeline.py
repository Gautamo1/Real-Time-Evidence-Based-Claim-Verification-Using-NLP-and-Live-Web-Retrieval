from src.retriever import retrieve_evidence
from src.semantic_filter import filter_evidence
from src.nli_model import predict
def verify_claim(claim: str, use_baseline: bool = False) -> dict:
    evidence = retrieve_evidence(claim)
    filtered_evidence = filter_evidence(claim, evidence)

    if use_baseline:
        prediction = 'SUPPORTS-Fake'
        confidence = 0.9

    else:
        prediction, confidence = predict(claim, filtered_evidence)

    result = {
        "claim": claim,
        "verdict": prediction,
        'confidence': confidence,
        'evidence': filtered_evidence,
        'model_used': 'baseline' if use_baseline else 'transformer'
    }

    return result