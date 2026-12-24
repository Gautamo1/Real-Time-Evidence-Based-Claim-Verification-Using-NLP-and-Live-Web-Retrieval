"""Evaluate the fine-tuned claim verifier on FEVER-format data.

Usage (from the repository root)::

    python -m src.evaluate --data data/raw/paper_dev.jsonl \
        --wiki-index data/cache/wiki_index.pkl --limit 2000 --output evaluation_report.json

Input is JSONL with FEVER-style records (``claim``, ``label``, optional
``evidence``). Evidence sentences are resolved from ``--wiki-index`` (a pickle
mapping article title -> ``{sentence_id: sentence}``, as built by
``notebooks/04_build_wiki_index.ipynb``) or, when present, taken directly from
an ``evidence_text`` field on the record. Records whose evidence cannot be
resolved are scored claim-only and counted separately in the report.

The checkpoint must pass the same trained-checkpoint validation as inference
(``src.nli_model.resolve_model_path``); an untrained fallback model is refused
so the report can never look like a real evaluation by accident.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.config import ID2LABEL, LABEL2ID, LABELS, MAX_SEQ_LENGTH
from src.nli_model import describe_model, resolve_model_path


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load FEVER-format JSONL records, raising on malformed JSON."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Line {line_no} of {path} is not a JSON object")
            records.append(item)
    return records


def _evidence_pairs(evidence: Any) -> Iterable[tuple[str, Any]]:
    """Yield ``(article_title, sentence_id)`` from a FEVER evidence field.

    Standard FEVER evidence entries are ``[annotation_id, wiki_url, title,
    sentence_id]`` in the dataset variant used by the training notebook;
    ``[title, sentence_id]`` pairs are also accepted.
    """
    if not isinstance(evidence, list):
        return
    for group in evidence:
        entries = group if isinstance(group, list) else [group]
        for entry in entries:
            if not isinstance(entry, (list, tuple)):
                continue
            if len(entry) >= 4:
                title, sentence_id = entry[2], entry[3]
            elif len(entry) == 2:
                title, sentence_id = entry[0], entry[1]
            else:
                continue
            if isinstance(title, str) and title and sentence_id is not None:
                yield title, sentence_id


def build_evidence_context(record: dict[str, Any], wiki_index: dict | None = None) -> str:
    """Return up to three deduplicated evidence sentences for a record."""
    direct = record.get("evidence_text")
    if isinstance(direct, str) and direct.strip():
        return " ".join(direct.split())
    if isinstance(direct, list):
        joined = " ".join(" ".join(str(part).split()) for part in direct if str(part).strip())
        if joined:
            return joined

    if not wiki_index:
        return ""

    sentences: list[str] = []
    seen: set[str] = set()
    for title, sentence_id in _evidence_pairs(record.get("evidence")):
        article = wiki_index.get(title)
        if article is None:
            continue
        sentence = None
        if isinstance(article, dict):
            sentence = article.get(sentence_id)
            if sentence is None:
                sentence = article.get(str(sentence_id))
        elif isinstance(article, (list, tuple)) and isinstance(sentence_id, int):
            if 0 <= sentence_id < len(article):
                sentence = article[sentence_id]
        if not isinstance(sentence, str) or not sentence.strip():
            continue
        cleaned = " ".join(sentence.split())
        if cleaned in seen:
            continue
        seen.add(cleaned)
        sentences.append(cleaned)
        if len(sentences) == 3:
            break
    return " ".join(sentences)


def build_eval_text(claim: str, context: str) -> str:
    """Build the exact input format used to train the NLI classifier."""
    claim = " ".join(claim.split())
    context = " ".join(context.split())
    return f"{claim} [SEP] {context}" if context else claim


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, Any]:
    """Compute accuracy, macro-F1 and a confusion matrix without sklearn."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("Cannot compute metrics on an empty dataset")

    label_ids = list(ID2LABEL)
    matrix = [[0 for _ in label_ids] for _ in label_ids]
    for truth, pred in zip(y_true, y_pred):
        if truth not in label_ids or pred not in label_ids:
            raise ValueError("Label id outside the configured label set")
        matrix[truth][pred] += 1

    total = len(y_true)
    per_class: dict[str, dict[str, float | int]] = {}
    for label_id in label_ids:
        tp = matrix[label_id][label_id]
        fp = sum(matrix[other][label_id] for other in label_ids if other != label_id)
        fn = sum(matrix[label_id][other] for other in label_ids if other != label_id)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[ID2LABEL[label_id]] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": sum(matrix[label_id]),
        }

    accuracy = sum(matrix[i][i] for i in label_ids) / total
    macro_f1 = sum(entry["f1"] for entry in per_class.values()) / len(label_ids)
    weighted_f1 = sum(
        per_class[ID2LABEL[i]]["f1"] * sum(matrix[i]) for i in label_ids
    ) / total
    return {
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "support": total,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": [ID2LABEL[i] for i in label_ids],
            "matrix": matrix,
        },
    }


def predict_texts(
    texts: Sequence[str],
    model_path: str,
    *,
    batch_size: int = 16,
    max_length: int = MAX_SEQ_LENGTH,
    device: str | None = None,
) -> list[int]:
    """Run batched inference with the checkpoint at ``model_path``."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if max_length < 1:
        raise ValueError("max_length must be >= 1")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=len(ID2LABEL),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    if device is None or device == "auto":
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(device)
    model.to(torch_device)
    model.eval()

    predictions: list[int] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            encodings = tokenizer(
                batch,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {key: value.to(torch_device) for key, value in encodings.items()}
            logits = model(**inputs).logits
            predictions.extend(int(idx) for idx in logits.argmax(dim=-1).cpu().tolist())
    return predictions


def evaluate_records(
    records: Sequence[dict[str, Any]],
    *,
    wiki_index: dict | None = None,
    limit: int | None = None,
    model_path: str | None = None,
    batch_size: int = 16,
    max_length: int = MAX_SEQ_LENGTH,
    device: str | None = None,
) -> dict[str, Any]:
    """Score ``records`` with the resolved fine-tuned checkpoint."""
    resolved_path, untrained = resolve_model_path(model_path)
    if untrained:
        raise ValueError(
            "Refusing to evaluate an untrained fallback model; train a checkpoint "
            "or clear ALLOW_UNTRAINED_FALLBACK."
        )

    texts: list[str] = []
    labels: list[int] = []
    skipped = Counter()
    evidence_available = 0
    claim_only = 0

    for record in records:
        if limit is not None and len(texts) >= limit:
            break
        claim = record.get("claim")
        label = record.get("label")
        if not isinstance(claim, str) or not claim.strip():
            skipped["missing_or_invalid_claim"] += 1
            continue
        if not isinstance(label, str) or label.strip().upper() not in LABEL2ID:
            skipped["unknown_or_missing_label"] += 1
            continue
        context = build_evidence_context(record, wiki_index)
        texts.append(build_eval_text(claim, context))
        labels.append(LABEL2ID[label.strip().upper()])
        if context:
            evidence_available += 1
        else:
            claim_only += 1

    if not texts:
        raise ValueError("No valid labelled records found to evaluate")

    predictions = predict_texts(
        texts,
        resolved_path,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
    )
    metrics = compute_metrics(labels, predictions)
    return {
        "model_path": resolved_path,
        "model_used": describe_model(resolved_path, False),
        "num_examples": len(texts),
        "evidence_available": evidence_available,
        "claim_only": claim_only,
        "skipped": dict(skipped),
        "labels": list(LABELS),
        "metrics": metrics,
    }


def run_evaluation(
    data_path: str | Path,
    *,
    wiki_index_path: str | Path | None = None,
    output_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Load data (and optional wiki index), evaluate, optionally write JSON."""
    records = load_jsonl(data_path)
    wiki_index = None
    if wiki_index_path:
        with Path(wiki_index_path).open("rb") as handle:
            wiki_index = pickle.load(handle)
        if not isinstance(wiki_index, dict):
            raise ValueError("wiki index must be a mapping of title -> sentences")

    report = evaluate_records(records, wiki_index=wiki_index, **kwargs)
    report["data_path"] = str(data_path)
    report["wiki_index"] = str(wiki_index_path) if wiki_index_path else None
    report["max_length"] = kwargs.get("max_length", MAX_SEQ_LENGTH)
    report["batch_size"] = kwargs.get("batch_size", 16)
    report["evaluated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if output_path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the fine-tuned claim verifier on FEVER-format JSONL."
    )
    parser.add_argument("--data", required=True, help="FEVER-format JSONL file")
    parser.add_argument(
        "--model-path",
        default=None,
        help="Trained checkpoint directory (default: src.config.TRAINED_MODEL_PATH)",
    )
    parser.add_argument(
        "--wiki-index",
        default=None,
        help="Pickle mapping title -> {sentence_id: sentence} for FEVER evidence",
    )
    parser.add_argument("--limit", type=_positive_int, default=None, help="Max examples")
    parser.add_argument("--batch-size", type=_positive_int, default=16)
    parser.add_argument("--max-length", type=_positive_int, default=MAX_SEQ_LENGTH)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", default=None, help="Write full JSON report to this path")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_evaluation(
        args.data,
        wiki_index_path=args.wiki_index,
        output_path=args.output,
        limit=args.limit,
        model_path=args.model_path,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
    )
    metrics = report["metrics"]
    print(f"Model: {report['model_used']}")
    print(
        f"Examples: {report['num_examples']} "
        f"(evidence: {report['evidence_available']}, claim-only: {report['claim_only']})"
    )
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    for label, values in metrics["per_class"].items():
        print(
            f"  {label}: precision={values['precision']:.4f} "
            f"recall={values['recall']:.4f} f1={values['f1']:.4f} "
            f"support={values['support']}"
        )
    if args.output:
        print(f"Report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
