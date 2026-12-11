from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from objrec.classic.cards.features import (
    DEFAULT_FEATURE_CONFIG,
    extract_corner_template,
    extract_features,
    match_templates,
)
from objrec.classic.cards.preprocessing import DEFAULT_PREPROC_CONFIG, extract_card
from objrec.common.dataset import Sample, load_dataset_info, load_split
from objrec.common.output import log, print_table

SVM_GRID: list[tuple[str, float]] = [
    ("linear", 0.01),
    ("linear", 0.1),
    ("rbf", 5.0),
    ("rbf", 10.0),
]


def _warp_split(
    samples: list[Sample],
    preproc_cfg: dict[str, Any],
) -> tuple[list[np.ndarray | None], list[int], float]:
    warped: list[np.ndarray | None] = []
    labels: list[int] = []
    t0 = time.perf_counter()
    for sample in samples:
        img = cv2.imread(str(sample.image_path))
        if img is None:
            log("WARN", f"Gagal membaca citra: {sample.image_path}")
            warped.append(None)
            labels.append(sample.class_id)
            continue
        card, _ = extract_card(img, preproc_cfg)
        warped.append(card)
        labels.append(sample.class_id)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(samples))
    return warped, labels, avg_ms


def _scores(y_true: list[int], y_pred: list[int], n_classes: int) -> tuple[float, float]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(n_classes)), average="macro", zero_division=0))
    return acc, macro_f1


def _select_template(
    train_warped: list[np.ndarray | None],
    train_labels: list[int],
    valid_warped: list[np.ndarray | None],
    valid_labels: list[int],
    feat_cfg: dict[str, Any],
    n_classes: int,
    avg_ms: float,
) -> tuple[tuple[float, float], np.ndarray, list[list[object]]]:
    corners = [extract_corner_template(w, feat_cfg) if w is not None else None for w in train_warped]
    templates = np.stack(
        [np.mean([c for c, y in zip(corners, train_labels) if c is not None and y == k], axis=0) for k in range(n_classes)]
    ).astype(np.float32)

    preds: list[int] = []
    failed = 0
    for w in valid_warped:
        if w is None:
            preds.append(-1)
            failed += 1
            continue
        preds.append(int(np.argmax(match_templates(extract_corner_template(w, feat_cfg), templates))))

    acc, macro_f1 = _scores(valid_labels, preds, n_classes)
    rows: list[list[object]] = [["Template (NCC)", "-", "-", f"{acc:.4f}", f"{macro_f1:.4f}", failed, f"{avg_ms:.1f}"]]
    return (macro_f1, acc), templates, rows


def _select_svm(
    train_warped: list[np.ndarray | None],
    train_labels: list[int],
    valid_warped: list[np.ndarray | None],
    valid_labels: list[int],
    feat_cfg: dict[str, Any],
    n_classes: int,
    avg_ms: float,
) -> tuple[tuple[float, float], Pipeline, dict[str, Any], list[list[object]]]:
    x_train = np.stack([extract_features(w, feat_cfg)[0] for w in train_warped if w is not None])
    y_train = np.array([y for w, y in zip(train_warped, train_labels) if w is not None], dtype=np.int32)
    valid_feats = [extract_features(w, feat_cfg)[0] if w is not None else None for w in valid_warped]
    log("CANDIDATE HOG+SVM", f"Train: {len(x_train)} sampel, dimensi fitur {x_train.shape[1]}")

    best_score = (-1.0, -1.0)
    best_model: Pipeline | None = None
    best_params: dict[str, Any] = {}
    rows: list[list[object]] = []

    for kernel, c_val in SVM_GRID:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel=kernel, C=c_val, probability=True, random_state=4073)),
        ])
        pipe.fit(x_train, y_train)
        preds: list[int] = []
        failed = 0
        for feat in valid_feats:
            if feat is None:
                preds.append(-1)
                failed += 1
            else:
                preds.append(int(pipe.predict(feat.reshape(1, -1))[0]))
        acc, macro_f1 = _scores(valid_labels, preds, n_classes)
        rows.append(["HOG+SVM", kernel, f"{c_val:g}", f"{acc:.4f}", f"{macro_f1:.4f}", failed, f"{avg_ms:.1f}"])
        if (macro_f1, acc) > best_score:
            best_score = (macro_f1, acc)
            best_model = pipe
            best_params = {"kernel": kernel, "C": c_val}

    assert best_model is not None
    return best_score, best_model, best_params, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/cards_classic"))
    parser.add_argument("--candidate", choices=("template", "svm", "both"), default="both")
    args = parser.parse_args()

    log("START", f"Memulai training & seleksi model Klasik Kartu (candidate={args.candidate})")
    info = load_dataset_info("cards", args.data_root)
    n_classes = len(info.class_names)
    train_samples = load_split("cards", "train", args.data_root)
    valid_samples = load_split("cards", "valid", args.data_root)

    preproc_cfg = dict(DEFAULT_PREPROC_CONFIG)
    feat_cfg = dict(DEFAULT_FEATURE_CONFIG)

    train_warped, train_labels, _ = _warp_split(train_samples, preproc_cfg)
    train_failed = sum(1 for w in train_warped if w is None)
    log("PREPROCESS", f"Train: {len(train_warped) - train_failed} kartu terdeteksi, {train_failed} gagal deteksi")
    valid_warped, valid_labels, valid_ms = _warp_split(valid_samples, preproc_cfg)
    valid_failed = sum(1 for w in valid_warped if w is None)
    log("PREPROCESS", f"Valid: {len(valid_warped) - valid_failed} kartu terdeteksi, {valid_failed} gagal deteksi")

    all_rows: list[list[object]] = []
    winner_score = (-1.0, -1.0)
    winner_model: Pipeline | None = None
    winner_templates: np.ndarray | None = None
    winner_config: dict[str, Any] = {}

    if args.candidate in ("template", "both"):
        score_t, templates, rows_t = _select_template(
            train_warped, train_labels, valid_warped, valid_labels, feat_cfg, n_classes, valid_ms
        )
        all_rows.extend(rows_t)
        if score_t > winner_score:
            winner_score = score_t
            winner_model = None
            winner_templates = templates
            winner_config = {
                "pipeline": "card_warp_corner_template",
                "class_names": info.class_names,
                "preprocessing": preproc_cfg,
                "features": feat_cfg,
                "valid_macro_f1": round(score_t[0], 4),
                "valid_accuracy": round(score_t[1], 4),
            }

    if args.candidate in ("svm", "both"):
        score_s, model_s, params_s, rows_s = _select_svm(
            train_warped, train_labels, valid_warped, valid_labels, feat_cfg, n_classes, valid_ms
        )
        all_rows.extend(rows_s)
        if score_s > winner_score:
            winner_score = score_s
            winner_model = model_s
            winner_templates = None
            winner_config = {
                "pipeline": "card_warp_hog_svm",
                "class_names": info.class_names,
                "preprocessing": preproc_cfg,
                "features": feat_cfg,
                "classifier": params_s,
                "valid_macro_f1": round(score_s[0], 4),
                "valid_accuracy": round(score_s[1], 4),
            }

    print_table(
        "Hasil Seleksi Model Klasik Kartu (valid)",
        ["Candidate", "Kernel", "C", "Accuracy", "Macro F1", "Failed", "Avg ms"],
        all_rows,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pipe_path = args.output_dir / "pipeline.joblib"
    tmpl_path = args.output_dir / "templates.npy"
    if winner_model is not None:
        joblib.dump(winner_model, pipe_path)
        if tmpl_path.exists():
            tmpl_path.unlink()
    else:
        assert winner_templates is not None
        np.save(tmpl_path, winner_templates)
        if pipe_path.exists():
            pipe_path.unlink()

    with (args.output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(winner_config, f, indent=2)

    log(
        "DONE",
        f"Pemenang: {winner_config['pipeline']} "
        f"(Acc={winner_config['valid_accuracy']:.4f}, F1={winner_config['valid_macro_f1']:.4f}) -> {args.output_dir}",
    )


if __name__ == "__main__":
    main()
