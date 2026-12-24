"""Tests for the retrieval -> filter -> classification pipeline contract."""
import pytest

from src import pipeline
from src.nli_model import MissingTrainedModelError


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("The Eiffel Tower is in Paris.", "The Eiffel Tower is in Paris."),
        ("  The   Eiffel\nTower is\tin Paris.  ", "The Eiffel Tower is in Paris."),
        ("x" * pipeline.MAX_CLAIM_LENGTH, "x" * pipeline.MAX_CLAIM_LENGTH),
    ],
)
def test_validate_claim_normalizes_whitespace(raw, expected):
    assert pipeline.validate_claim(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "\n\t", None, 123, ["a claim"], "x" * (pipeline.MAX_CLAIM_LENGTH + 1)])
def test_validate_claim_rejects_invalid_input(raw):
    with pytest.raises(ValueError):
        pipeline.validate_claim(raw)


def test_verify_claim_fails_before_retrieval_without_trained_model(monkeypatch):
    retrieval_called = []

    def fake_get_model_name():
        raise MissingTrainedModelError("no checkpoint")

    def fake_retrieve(claim):
        retrieval_called.append(claim)
        return []

    monkeypatch.setattr(pipeline, "get_model_name", fake_get_model_name)
    monkeypatch.setattr(pipeline, "retrieve_evidence", fake_retrieve)

    with pytest.raises(MissingTrainedModelError):
        pipeline.verify_claim("A claim")
    assert retrieval_called == []


def test_verify_claim_returns_verdict_evidence_and_actual_model(monkeypatch):
    candidates = [
        {"text": "candidate A", "url": "https://a.example", "source": "a.example", "title": "A"},
        {"text": "candidate B", "url": "https://b.example", "source": "b.example", "title": "B"},
    ]
    top = [
        {"text": "Paris is the capital of France.", "url": "https://wiki.example/paris", "source": "wikipedia.org", "title": "Paris"},
        {"text": "The Eiffel Tower is in Paris.", "url": "https://a.example/eiffel", "source": "a.example", "title": "Eiffel"},
    ]
    calls = {}

    def fake_get_model_name():
        return "fine-tuned:models/distilbert"

    def fake_retrieve(claim):
        calls["retrieve"] = claim
        return candidates

    def fake_filter(claim, cands, top_k=5):
        calls["filter"] = (claim, cands)
        return top

    def fake_predict(claim, evidence):
        calls["predict"] = (claim, evidence)
        return "SUPPORTS", 0.93

    monkeypatch.setattr(pipeline, "get_model_name", fake_get_model_name)
    monkeypatch.setattr(pipeline, "retrieve_evidence", fake_retrieve)
    monkeypatch.setattr(pipeline, "filter_evidence", fake_filter)
    monkeypatch.setattr(pipeline, "predict", fake_predict)

    result = pipeline.verify_claim("  The Eiffel   Tower is in Paris. ")

    assert calls["retrieve"] == "The Eiffel Tower is in Paris."
    assert calls["filter"] == ("The Eiffel Tower is in Paris.", candidates)
    assert calls["predict"] == ("The Eiffel Tower is in Paris.", top)
    assert result == {
        "claim": "The Eiffel Tower is in Paris.",
        "verdict": "SUPPORTS",
        "confidence": 0.93,
        "evidence": ["Paris is the capital of France.", "The Eiffel Tower is in Paris."],
        "sources": [
            {"title": "Paris", "url": "https://wiki.example/paris", "source": "wikipedia.org"},
            {"title": "Eiffel", "url": "https://a.example/eiffel", "source": "a.example"},
        ],
        "model_used": "fine-tuned:models/distilbert",
    }


def test_verify_claim_handles_no_evidence(monkeypatch):
    monkeypatch.setattr(pipeline, "get_model_name", lambda: "fine-tuned:models/distilbert")
    monkeypatch.setattr(pipeline, "retrieve_evidence", lambda claim: [])
    monkeypatch.setattr(pipeline, "filter_evidence", lambda claim, cands: [])
    monkeypatch.setattr(pipeline, "predict", lambda claim, evidence: ("NOT ENOUGH INFO", 0.6))

    result = pipeline.verify_claim("Some obscure claim.")
    assert result["verdict"] == "NOT ENOUGH INFO"
    assert result["evidence"] == []
    assert result["sources"] == []


def test_verify_claim_does_not_accept_use_baseline_switch(monkeypatch):
    # The old signature silently accepted use_baseline and only relabelled
    # model_used; it was removed rather than misreporting an unused baseline.
    with pytest.raises(TypeError):
        pipeline.verify_claim("A claim", use_baseline=True)
