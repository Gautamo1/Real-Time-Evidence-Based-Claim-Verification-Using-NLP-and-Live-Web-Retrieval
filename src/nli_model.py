"""DistilBERT-based claim/evidence classifier.

The fine-tuned checkpoint is produced by ``notebooks/03_training_with_evidence.ipynb``
and stored in ``models/distilbert`` (gitignored, not shipped with the repo).
Loading a randomly initialised classification head on top of the base model
produces meaningless verdicts, so inference now **fails explicitly** unless a
fine-tuned checkpoint is present. Set ``ALLOW_UNTRAINED_FALLBACK=1`` only for
plumbing/smoke checks; the result then reports an ``untrained-fallback`` model
name.

Heavy ML imports (torch, transformers) are loaded lazily so the rest of the
package can be imported and tested without the multi-GB stack installed.
"""
from __future__ import annotations

import json
import os
import struct
import zipfile
from functools import lru_cache

from src.config import BASE_MODEL, ID2LABEL, LABEL2ID, MAX_SEQ_LENGTH, TRAINED_MODEL_PATH


class MissingTrainedModelError(RuntimeError):
    """Raised when no fine-tuned checkpoint exists and fallback is disabled."""


def _safetensors_header(path: str) -> dict | None:
    try:
        with open(path, "rb") as handle:
            raw_len = handle.read(8)
            if len(raw_len) != 8:
                return None
            header_len = struct.unpack("<Q", raw_len)[0]
            # A sane header is a small JSON object; refuse absurd lengths.
            if header_len <= 0 or header_len > 64 * 1024 * 1024:
                return None
            header = json.loads(handle.read(header_len).decode("utf-8"))
        return header if isinstance(header, dict) else None
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _has_trained_classification_head(ckpt_dir: str) -> bool:
    """Verify weight files exist and contain a trained 3-class NLI head.

    ``config.json`` alone also exists in every base DistilBERT checkout, so a
    bare base model would previously be accepted and given a freshly
    initialised classification head. Require actual weights with the
    ``pre_classifier`` + ``classifier`` parameters sized for the three FEVER
    labels.
    """
    safetensors_path = os.path.join(ckpt_dir, "model.safetensors")
    if os.path.isfile(safetensors_path):
        header = _safetensors_header(safetensors_path)
        if header is None:
            return False
        keys = set(header) - {"__metadata__"}
        if not any(k.startswith("pre_classifier.") for k in keys):
            return False
        classifier = header.get("classifier.weight")
        if not isinstance(classifier, dict):
            return False
        shape = classifier.get("shape")
        if not isinstance(shape, list) or not shape or shape[0] != len(ID2LABEL):
            return False
        return True

    bin_path = os.path.join(ckpt_dir, "pytorch_model.bin")
    if os.path.isfile(bin_path):
        # Avoid executing pickle payloads: inspect the zip archive namelist of
        # the standard PyTorch >= 1.6 zip serialization format only.
        try:
            with zipfile.ZipFile(bin_path) as archive:
                names = archive.namelist()
        except (OSError, zipfile.BadZipFile):
            return False
        return any("pre_classifier" in n for n in names) and any(
            "classifier" in n for n in names
        )

    return False


def _is_trained_checkpoint(path: str | None) -> bool:
    return (
        bool(path)
        and os.path.isdir(path)
        and os.path.isfile(os.path.join(path, "config.json"))
        and _has_trained_classification_head(path)
    )


def resolve_model_path(
    trained_path: str | None = None,
    allow_untrained_fallback: bool | None = None,
) -> tuple[str, bool]:
    """Return ``(model_path, is_untrained_fallback)``.

    Raises ``MissingTrainedModelError`` if the fine-tuned checkpoint is absent
    and the explicit fallback environment flag is not enabled.
    """
    path = TRAINED_MODEL_PATH if trained_path is None else trained_path
    if _is_trained_checkpoint(path):
        return path, False

    if allow_untrained_fallback is None:
        allow_untrained_fallback = os.getenv("ALLOW_UNTRAINED_FALLBACK", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
    if allow_untrained_fallback:
        return BASE_MODEL, True

    raise MissingTrainedModelError(
        f"No fine-tuned model checkpoint found at '{path}'. "
        "Train it with notebooks/03_training_with_evidence.ipynb, or set "
        "ALLOW_UNTRAINED_FALLBACK=1 to run with the untrained base model "
        "(predictions are not meaningful)."
    )


def describe_model(path: str, untrained: bool) -> str:
    return f"untrained-fallback:{path}" if untrained else f"fine-tuned:{path}"


def get_model_name() -> str:
    path, untrained = resolve_model_path()
    return describe_model(path, untrained)


@lru_cache(maxsize=1)
def _load():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path, untrained = resolve_model_path()
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        num_labels=len(ID2LABEL),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device, describe_model(path, untrained)


def tokenize_pair(claim: str, evidence: list[str]) -> dict:
    tokenizer, _model, _device, _name = _load()
    evidence_text = " ".join(e[:150] for e in evidence[:2])
    return tokenizer(
        claim,
        evidence_text,
        truncation=True,
        padding="max_length",
        max_length=MAX_SEQ_LENGTH,
        return_tensors="pt",
    )


def predict(claim: str, evidence: list[dict]) -> tuple[str, float]:
    """Return ``(label, confidence)`` for a claim given retrieved evidence dicts."""
    import torch

    tokenizer, model, device, _name = _load()
    evidence_texts = [e["text"] for e in evidence]
    encodings = tokenize_pair(claim, evidence_texts)
    inputs = {k: v.to(device) for k, v in encodings.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        confidence, prediction = torch.max(probs, dim=-1)

    return ID2LABEL[int(prediction.item())], float(confidence.item())
