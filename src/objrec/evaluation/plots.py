from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from objrec.common.types import RecognitionResult
from objrec.evaluation.metrics import NOT_DETECTED


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, out_path: Path) -> None:
    n = len(class_names)
    col_labels = [*class_names, NOT_DETECTED]
    large = n > 10
    fig_w, fig_h = (18, 16) if large else (7, 5.5)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    ax.set_xticks(range(len(col_labels)))
    ax.set_yticks(range(n))
    ax.set_xticklabels(col_labels, rotation=90 if large else 30, ha="center" if large else "right", fontsize=7 if large else 10)
    ax.set_yticklabels(class_names, fontsize=7 if large else 10)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Ground truth")
    ax.set_title(title)

    threshold = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            if large and val == 0:
                continue
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                fontsize=6 if large else 11,
                color="white" if val > threshold else "black",
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def annotate_result(image_bgr: np.ndarray, result: RecognitionResult, true_label: str) -> np.ndarray:
    annotated = image_bgr.copy()
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)
        text = f"{box.label} {box.confidence:.2f}"
        cv2.putText(annotated, text, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2, cv2.LINE_AA)

    pred = result.label if result.label is not None else NOT_DETECTED
    conf = f" ({result.confidence:.2f})" if result.confidence is not None else ""
    color = (0, 160, 0) if result.label == true_label else (0, 0, 220)
    lines = [f"GT: {true_label}", f"Pred: {pred}{conf}"]
    for i, line in enumerate(lines):
        y = 28 + i * 28
        cv2.putText(annotated, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(annotated, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return annotated
