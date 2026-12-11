from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

NOT_DETECTED = "tidak terdeteksi"


def compute_metrics(
    y_true: list[str],
    y_pred: list[str | None],
    class_names: list[str],
    elapsed_ms: list[float],
) -> tuple[dict[str, Any], np.ndarray]:
    pred_filled = [p if p is not None else NOT_DETECTED for p in y_pred]
    acc = float(accuracy_score(y_true, pred_filled))
    macro_f1 = float(f1_score(y_true, pred_filled, labels=class_names, average="macro", zero_division=0))

    cm_labels = [*class_names, NOT_DETECTED]
    cm = confusion_matrix(y_true, pred_filled, labels=cm_labels)[: len(class_names)]

    times = np.array(elapsed_ms, dtype=np.float64)
    metrics: dict[str, Any] = {
        "n_images": len(y_true),
        "n_correct": int(sum(t == p for t, p in zip(y_true, pred_filled))),
        "n_not_detected": int(sum(p is None for p in y_pred)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "mean_ms": round(float(times.mean()), 2),
        "std_ms": round(float(times.std()), 2),
        "median_ms": round(float(np.median(times)), 2),
    }
    return metrics, cm
