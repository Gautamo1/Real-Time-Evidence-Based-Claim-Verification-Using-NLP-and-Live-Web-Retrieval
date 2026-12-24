"""Unit tests for model resolution and untrained-fallback refusal."""
import json
import struct

import pytest

from src import nli_model
from src.config import BASE_MODEL
from src.nli_model import (
    MissingTrainedModelError,
    describe_model,
    get_model_name,
    resolve_model_path,
)


def _write_safetensors(path, header):
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _make_checkpoint(tmp_path, header=None):
    ckpt = tmp_path / "distilbert"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    _write_safetensors(
        ckpt / "model.safetensors",
        header
        if header is not None
        else {
            "pre_classifier.weight": {"dtype": "F32", "shape": [768, 768]},
            "classifier.weight": {"dtype": "F32", "shape": [3, 768]},
        },
    )
    return ckpt


def test_resolve_model_path_accepts_fine_tuned_checkpoint(tmp_path):
    ckpt = _make_checkpoint(tmp_path)
    path, untrained = resolve_model_path(str(ckpt), allow_untrained_fallback=False)
    assert path == str(ckpt)
    assert untrained is False


def test_resolve_model_path_rejects_incomplete_checkpoint_dir(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(MissingTrainedModelError):
        resolve_model_path(str(empty), allow_untrained_fallback=False)


def test_resolve_model_path_rejects_config_only_base_checkout(tmp_path):
    ckpt = tmp_path / "distilbert"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(MissingTrainedModelError):
        resolve_model_path(str(ckpt), allow_untrained_fallback=False)


def test_resolve_model_path_rejects_weights_without_trained_head(tmp_path):
    # A base DistilBertModel checkpoint has encoder weights but no NLI head.
    ckpt = _make_checkpoint(
        tmp_path,
        header={"distilbert.transformer.layer.0.weight": {"dtype": "F32", "shape": [768, 768]}},
    )
    with pytest.raises(MissingTrainedModelError):
        resolve_model_path(str(ckpt), allow_untrained_fallback=False)


def test_resolve_model_path_rejects_wrong_label_count(tmp_path):
    ckpt = tmp_path / "binary"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    _write_safetensors(
        ckpt / "model.safetensors",
        {
            "pre_classifier.weight": {"dtype": "F32", "shape": [768, 768]},
            "classifier.weight": {"dtype": "F32", "shape": [2, 768]},
        },
    )
    with pytest.raises(MissingTrainedModelError):
        resolve_model_path(str(ckpt), allow_untrained_fallback=False)


def test_resolve_model_path_rejects_corrupt_weights(tmp_path):
    ckpt = tmp_path / "distilbert"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    (ckpt / "model.safetensors").write_bytes(b"not a safetensors file")
    with pytest.raises(MissingTrainedModelError):
        resolve_model_path(str(ckpt), allow_untrained_fallback=False)


def test_resolve_model_path_refuses_missing_checkpoint_by_default(tmp_path):
    missing = tmp_path / "does-not-exist"
    with pytest.raises(MissingTrainedModelError, match="ALLOW_UNTRAINED_FALLBACK"):
        resolve_model_path(str(missing), allow_untrained_fallback=False)


def test_resolve_model_path_explicit_fallback_is_flagged(tmp_path):
    missing = tmp_path / "does-not-exist"
    path, untrained = resolve_model_path(str(missing), allow_untrained_fallback=True)
    assert (path, untrained) == (BASE_MODEL, True)


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", " Yes "])
def test_env_fallback_flag_enables_untrained_mode(tmp_path, monkeypatch, value):
    monkeypatch.setenv("ALLOW_UNTRAINED_FALLBACK", value)
    path, untrained = resolve_model_path(str(tmp_path / "missing"))
    assert (path, untrained) == (BASE_MODEL, True)


@pytest.mark.parametrize("value", ["", "0", "false", "no"])
def test_env_fallback_flag_off_refuses_untrained_mode(tmp_path, monkeypatch, value):
    monkeypatch.setenv("ALLOW_UNTRAINED_FALLBACK", value)
    with pytest.raises(MissingTrainedModelError):
        resolve_model_path(str(tmp_path / "missing"))


def test_get_model_name_reports_default_trained_path(tmp_path, monkeypatch):
    ckpt = _make_checkpoint(tmp_path)
    monkeypatch.setattr(nli_model, "TRAINED_MODEL_PATH", str(ckpt))
    monkeypatch.delenv("ALLOW_UNTRAINED_FALLBACK", raising=False)
    assert get_model_name() == f"fine-tuned:{ckpt}"


def test_get_model_name_reports_fallback_distinctly(tmp_path, monkeypatch):
    monkeypatch.setattr(nli_model, "TRAINED_MODEL_PATH", str(tmp_path / "missing"))
    monkeypatch.setenv("ALLOW_UNTRAINED_FALLBACK", "1")
    assert get_model_name() == f"untrained-fallback:{BASE_MODEL}"


def test_describe_model_labels():
    assert describe_model("models/distilbert", False) == "fine-tuned:models/distilbert"
    assert describe_model("distilbert-base-uncased", True) == "untrained-fallback:distilbert-base-uncased"
