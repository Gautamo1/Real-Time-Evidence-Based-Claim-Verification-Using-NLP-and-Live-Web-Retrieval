"""Tests for harness-free evaluation helpers (no torch/transformers needed)."""
import json

import pytest

from src.evaluate import (
    build_eval_text,
    build_evidence_context,
    compute_metrics,
    evaluate_records,
    load_jsonl,
)
from src.nli_model import MissingTrainedModelError


def test_compute_metrics_accuracy_macro_f1_and_confusion_matrix():
    # Labels: 0 SUPPORTS, 1 REFUTES, 2 NOT ENOUGH INFO
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    metrics = compute_metrics(y_true, y_pred)

    assert metrics["support"] == 6
    assert metrics["accuracy"] == pytest.approx(4 / 6, abs=1e-6)
    # SUPPORTS: tp=1 fp=1 fn=1 -> p=0.5 r=0.5 f1=0.5
    # REFUTES:  tp=2 fp=1 fn=0 -> p=2/3 r=1.0 f1=0.8
    # NEI:      tp=1 fp=0 fn=1 -> p=1.0 r=0.5 f1=2/3
    assert metrics["per_class"]["SUPPORTS"]["f1"] == pytest.approx(0.5)
    assert metrics["per_class"]["REFUTES"]["f1"] == pytest.approx(0.8)
    assert metrics["per_class"]["NOT ENOUGH INFO"]["f1"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["macro_f1"] == pytest.approx((0.5 + 0.8 + 2 / 3) / 3, abs=1e-6)
    assert metrics["confusion_matrix"]["labels"] == [
        "SUPPORTS",
        "REFUTES",
        "NOT ENOUGH INFO",
    ]
    assert metrics["confusion_matrix"]["matrix"] == [
        [1, 1, 0],
        [0, 2, 0],
        [1, 0, 1],
    ]


def test_compute_metrics_rejects_empty_or_mismatched_inputs():
    with pytest.raises(ValueError):
        compute_metrics([], [])
    with pytest.raises(ValueError):
        compute_metrics([0], [0, 1])
    with pytest.raises(ValueError):
        compute_metrics([0], [7])


def test_build_evidence_context_prefers_direct_text_then_wiki_index():
    assert build_evidence_context({"evidence_text": "  Direct   sentence. "}) == (
        "Direct sentence."
    )
    assert build_evidence_context({"evidence_text": ["One.", " Two. "]}) == "One. Two."

    wiki_index = {
        "Paris": {0: "Paris is in France.", 1: "Paris is the capital of France."},
        "Eiffel_Tower": {2: "The Eiffel Tower is in Paris."},
    }
    record = {
        "evidence": [
            [
                [1, "https://en.wikipedia.org/wiki/Paris", "Paris", 0],
                [1, "https://en.wikipedia.org/wiki/Paris", "Paris", 1],
                [2, "https://en.wikipedia.org/wiki/Eiffel_Tower", "Eiffel_Tower", 2],
            ]
        ]
    }
    context = build_evidence_context(record, wiki_index)
    assert context == (
        "Paris is in France. Paris is the capital of France. The Eiffel Tower is in Paris."
    )

    # Pair form and deduplication; max three sentences.
    wiki_index["X"] = ["A.", "A.", "B.", "C.", "D."]
    record = {"evidence": [[["X", 0], ["X", 1], ["X", 2], ["X", 3], ["X", 4]]]}
    assert build_evidence_context(record, wiki_index) == "A. B. C."
    assert build_evidence_context({"evidence": [[["Missing", 0]]]}, wiki_index) == ""


def test_build_eval_text_matches_training_format():
    assert build_eval_text("  The   claim ", " Evidence  sentence. ") == (
        "The claim [SEP] Evidence sentence."
    )
    assert build_eval_text("Claim only", "") == "Claim only"


def test_load_jsonl_reports_line_numbers(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text('{"claim": "a", "label": "SUPPORTS"}\n\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 3"):
        load_jsonl(data)


def test_evaluate_records_refuses_missing_checkpoint_before_predicting(tmp_path):
    with pytest.raises(MissingTrainedModelError):
        evaluate_records(
            [{"claim": "A claim", "label": "SUPPORTS"}],
            model_path=str(tmp_path / "missing"),
        )


def test_evaluate_records_skips_invalid_and_calls_predictor(tmp_path, monkeypatch):
    from src import evaluate as evaluate_module

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    import struct

    header = json.dumps(
        {
            "pre_classifier.weight": {"dtype": "F32", "shape": [768, 768]},
            "classifier.weight": {"dtype": "F32", "shape": [3, 768]},
        }
    ).encode()
    (ckpt / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)

    captured = {}

    def fake_predict(texts, model_path, *, batch_size, max_length, device):
        captured["texts"] = list(texts)
        captured["model_path"] = model_path
        return [0, 2]

    monkeypatch.setattr(evaluate_module, "predict_texts", fake_predict)
    records = [
        {"claim": "Paris is in France.", "label": "SUPPORTS", "evidence_text": "Paris is in France."},
        {"claim": "No label"},
        {"claim": "  ", "label": "REFUTES"},
        {"claim": "Unlabelled claim", "label": "MAYBE"},
        {"claim": "Water boils at 50C.", "label": "refutes"},
    ]
    report = evaluate_records(records, model_path=str(ckpt), batch_size=4)
    assert captured["model_path"] == str(ckpt)
    assert captured["texts"] == [
        "Paris is in France. [SEP] Paris is in France.",
        "Water boils at 50C.",
    ]
    assert report["num_examples"] == 2
    assert report["evidence_available"] == 1
    assert report["claim_only"] == 1
    assert report["skipped"] == {"unknown_or_missing_label": 2, "missing_or_invalid_claim": 1}
    assert report["metrics"]["accuracy"] == pytest.approx(0.5)
