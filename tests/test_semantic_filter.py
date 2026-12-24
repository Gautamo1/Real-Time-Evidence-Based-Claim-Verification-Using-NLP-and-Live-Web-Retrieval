"""Tests for semantic evidence ranking (no sentence-transformers needed)."""
import numpy as np
import pytest

from src import semantic_filter
from src.semantic_filter import filter_evidence, rank_by_similarity


def test_rank_by_similarity_orders_descending_and_limits_top_k():
    scores = rank_by_similarity([1.0, 0.0], [[0.0, 1.0], [1.0, 0.0], [0.8, 0.2]], top_k=2)
    assert scores == [1, 2]


def test_rank_by_similarity_single_candidate_2d_and_1d_regression():
    # Previous torch.squeeze() turned a single score into a 0-d tensor.
    assert rank_by_similarity([1.0, 0.0], [[1.0, 0.0]], top_k=5) == [0]
    assert rank_by_similarity([1.0, 0.0], [0.9, 0.1], top_k=5) == [0]


def test_rank_by_similarity_edge_cases():
    assert rank_by_similarity([1.0, 0.0], [], top_k=5) == []
    assert rank_by_similarity([1.0, 0.0], [[1.0, 0.0]], top_k=0) == []
    assert rank_by_similarity([0.0, 0.0], [[0.0, 0.0], [1.0, 0.0]], top_k=2) == [0, 1]
    assert rank_by_similarity([1.0, 0.0], [[1.0, 0.0], [1.0, 0.0]], top_k=5) == [0, 1]


class FakeModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts, convert_to_numpy=True):
        self.calls.append(texts)
        if isinstance(texts, str):
            return np.array([1.0, 0.0, 0.0])
        vectors = {
            "low": [0.0, 0.0, 1.0],
            "high": [1.0, 0.0, 0.0],
            "mid": [0.6, 0.8, 0.0],
        }
        return np.array([vectors[t] for t in texts])


def test_filter_evidence_uses_model_and_preserves_candidate_dicts(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(semantic_filter, "get_model", lambda: fake)
    candidates = [
        {"text": "low", "source": "a"},
        {"text": "high", "source": "b"},
        {"text": "mid", "source": "c"},
    ]
    result = filter_evidence("claim", candidates, top_k=2)
    assert [c["text"] for c in result] == ["high", "mid"]
    assert result[0] is candidates[1]
    assert fake.calls == ["claim", ["low", "high", "mid"]]


def test_filter_evidence_single_candidate_and_empty(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(semantic_filter, "get_model", lambda: fake)
    assert filter_evidence("claim", [{"text": "high"}], top_k=5) == [{"text": "high"}]
    assert filter_evidence("claim", []) == []
    assert filter_evidence("claim", [{"text": "high"}], top_k=0) == []
