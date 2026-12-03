"""Prediction statistics and subject-first replica aggregation.

Confusion-matrix rows are true labels and columns are predicted labels.
Accuracy is in percent; macro-F1 and Cohen's kappa are unscaled. All declared
classes enter macro-F1, with zero for a class having no true or predicted items.
Undefined kappa is None (rather than a fabricated zero). Empty inputs fail.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
import numbers

import numpy as np

__all__ = ["classification_metrics", "metrics_from_confusion", "aggregate_replicas"]
_METRICS = ("accuracy_percent", "macro_f1", "kappa")


def _array(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _integer_array(value, name: str) -> np.ndarray:
    array = _array(value)
    if array.dtype.kind not in "iu" or array.dtype.kind == "b":
        raise ValueError(f"{name} must contain integer counts or labels")
    if np.any(array < 0) or np.any(array > np.iinfo(np.int64).max):
        raise ValueError(f"{name} contains out-of-range values")
    return array.astype(np.int64, copy=False)


def metrics_from_confusion(confusion_matrix) -> dict:
    """Compute classification statistics from a nonempty square count matrix."""
    confusion = _integer_array(confusion_matrix, "confusion_matrix")
    if confusion.ndim != 2 or confusion.shape[0] == 0 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError("confusion_matrix must be nonempty and square")
    total = sum(int(value) for value in confusion.flat)
    if total == 0:
        raise ValueError("cannot evaluate zero predictions")
    counts = confusion.astype(np.float64)
    true_counts, predicted_counts = counts.sum(axis=1), counts.sum(axis=0)
    correct = float(np.trace(counts))
    denominator = true_counts + predicted_counts
    f1 = np.divide(2.0 * counts.diagonal(), denominator,
                   out=np.zeros_like(denominator), where=denominator != 0)
    accuracy = correct / total
    expected = float(np.dot(true_counts / total, predicted_counts / total))
    kappa = (accuracy - expected) / (1.0 - expected) if expected < 1.0 else None
    return {"samples": total, "classes": int(confusion.shape[0]),
            "confusion_matrix": confusion.tolist(), "accuracy_percent": 100.0 * accuracy,
            "macro_f1": float(f1.mean()), "kappa": float(kappa) if kappa is not None else None}


def classification_metrics(y_true, y_pred, classes: int | None = None) -> dict:
    """Evaluate integer class IDs in [0, classes), accepting NumPy or torch arrays.

    Pass the dataset's fixed class count so absent classes are retained.
    If omitted, classes is max(observed class IDs) + 1. Logits are not accepted.
    """
    truth, prediction = _integer_array(y_true, "y_true"), _integer_array(y_pred, "y_pred")
    if truth.ndim != 1 or truth.shape != prediction.shape or truth.size == 0:
        raise ValueError("y_true and y_pred must be equal-length nonempty 1-D label vectors")
    observed = max(int(truth.max()), int(prediction.max())) + 1
    if classes is None:
        classes = observed
    if isinstance(classes, bool) or not isinstance(classes, numbers.Integral) or classes < observed:
        raise ValueError("classes must be a positive integer covering every label")
    confusion = np.zeros((int(classes), int(classes)), dtype=np.int64)
    np.add.at(confusion, (truth, prediction), 1)
    return metrics_from_confusion(confusion)


def aggregate_replicas(rows: Iterable[Mapping]) -> dict:
    """Average replica metrics within subject, then average subjects equally.

    Each row has ``subject``, ``replica`` and either direct metric keys or a
    ``metrics`` mapping from classification_metrics(). Duplicate subject/replica
    pairs fail. Replica counts may differ and are reported explicitly; neither
    trial counts nor replica counts weight a subject. Confusions are not pooled.

    Across-subject SD uses ddof=1 and is None for fewer than two subjects.
    Undefined kappa propagates to that subject and the group metric; it is never
    silently dropped. Missing metric keys or non-finite numbers fail.
    """
    grouped = defaultdict(list)
    seen = set()
    for row in rows:
        subject, replica = row["subject"], row["replica"]
        if subject is None or replica is None:
            raise ValueError("subject and replica identifiers must not be None")
        pair = (subject, replica)
        if pair in seen:
            raise ValueError(f"duplicate subject/replica: {pair!r}")
        seen.add(pair)
        metrics = row.get("metrics", row)
        values = {}
        for key in _METRICS:
            value = metrics[key]
            if key == "kappa" and value is None:
                values[key] = None
                continue
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not np.isfinite(value):
                raise ValueError(f"{key} must be finite (only undefined kappa may be None)")
            low, high = (0, 100) if key == "accuracy_percent" else ((0, 1) if key == "macro_f1" else (-1, 1))
            if not low <= value <= high:
                raise ValueError(f"{key} outside [{low}, {high}]")
            values[key] = float(value)
        grouped[subject].append((replica, values))
    if not grouped:
        raise ValueError("cannot aggregate zero subjects")
    per_subject = []
    for subject, replicas in grouped.items():
        means = {key: (None if any(values[key] is None for _, values in replicas)
                       else float(np.mean([values[key] for _, values in replicas]))) for key in _METRICS}
        per_subject.append({"subject": subject, "replicas": len(replicas),
                            "replica_ids": [replica for replica, _ in replicas], **means})
    summaries = {}
    for key in _METRICS:
        values = [row[key] for row in per_subject]
        undefined = sum(value is None for value in values)
        summaries[key] = {"mean": None if undefined else float(np.mean(values)),
                          "sample_sd": (float(np.std(values, ddof=1)) if not undefined and len(values) > 1 else None),
                          "undefined_subjects": undefined}
    return {"subjects": len(grouped), "replicas": len(seen), "sd_ddof": 1,
            "metrics": summaries, "per_subject": per_subject}
