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

from objrec.classic.rps.detector import DEFAULT_DETECTOR_CONFIG, detect_hand_roi, train_hand_detector
from objrec.classic.rps.features import DEFAULT_FEATURE_CONFIG, extract_features, extract_hog_features
from objrec.classic.rps.preprocessing import DEFAULT_PREPROC_CONFIG, extract_hand_roi, load_face_cascade
from objrec.common.dataset import Sample, load_dataset_info, load_split, yolo_to_xyxy
from objrec.common.output import log, print_table

SVM_GRID: list[tuple[str, float]] = [
    ("rbf", 0.5),
    ("rbf", 1.0),
    ("rbf", 5.0),
    ("rbf", 10.0),
    ("linear", 0.5),
    ("linear", 1.0),
]


def _rotate(image: np.ndarray, angle: float, *, is_mask: bool = False) -> np.ndarray:
    h, w = image.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    return cv2.warpAffine(image, mat, (w, h), flags=interp, borderMode=cv2.BORDER_REPLICATE)


def _extract_split_a(
    samples: list[Sample],
    face_cascade: cv2.CascadeClassifier,
    preproc_cfg: dict[str, Any],
    feat_cfg: dict[str, Any],
    *,
    augment: bool,
) -> tuple[list[np.ndarray | None], list[int], float]:
    features: list[np.ndarray | None] = []
    labels: list[int] = []
    t0 = time.perf_counter()
    for sample in samples:
        img = cv2.imread(str(sample.image_path))
        if img is None:
            log("WARN", f"Gagal membaca citra: {sample.image_path}")
            features.append(None)
            labels.append(sample.class_id)
            continue
        roi_bgr, roi_mask, _ = extract_hand_roi(img, face_cascade, preproc_cfg)
        if roi_bgr is None or roi_mask is None:
            features.append(None)
            labels.append(sample.class_id)
            continue

        vec, _ = extract_features(roi_bgr, roi_mask, feat_cfg, visualize=False)
        features.append(vec)
        labels.append(sample.class_id)

        if augment:
            pairs = [
                (cv2.flip(roi_bgr, 1), cv2.flip(roi_mask, 1)),
                (_rotate(roi_bgr, -10.0), _rotate(roi_mask, -10.0, is_mask=True)),
                (_rotate(roi_bgr, 10.0), _rotate(roi_mask, 10.0, is_mask=True)),
            ]
            for aug_bgr, aug_mask in pairs:
                aug_vec, _ = extract_features(aug_bgr, aug_mask, feat_cfg, visualize=False)
                features.append(aug_vec)
                labels.append(sample.class_id)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(samples))
    return features, labels, avg_ms


def _extract_train_b(
    samples: list[Sample],
    det_cfg: dict[str, Any],
    feat_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    roi_size = int(det_cfg["roi_size"])
    pad_ratio = float(det_cfg["roi_pad_ratio"])
    features: list[np.ndarray] = []
    labels: list[int] = []

    for sample in samples:
        img = cv2.imread(str(sample.image_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        x1, y1, x2, y2 = yolo_to_xyxy(sample.bbox_xywh_norm, w, h)
        if x2 <= x1 or y2 <= y1:
            continue
        pad = int(round(max(x2 - x1, y2 - y1) * pad_ratio))
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        roi_bgr = cv2.resize(img[cy1:cy2, cx1:cx2], (roi_size, roi_size), interpolation=cv2.INTER_AREA)

        crops = [
            roi_bgr,
            cv2.flip(roi_bgr, 1),
            _rotate(roi_bgr, -10.0),
            _rotate(roi_bgr, 10.0),
        ]
        for crop in crops:
            vec, _ = extract_hog_features(crop, feat_cfg, visualize=False)
            features.append(vec)
            labels.append(sample.class_id)

    return np.stack(features), np.array(labels, dtype=np.int32)


def _extract_valid_b(
    samples: list[Sample],
    detector: dict[str, Any],
    det_cfg: dict[str, Any],
    feat_cfg: dict[str, Any],
) -> tuple[list[np.ndarray | None], list[int], float]:
    features: list[np.ndarray | None] = []
    labels: list[int] = []
    t0 = time.perf_counter()
    for sample in samples:
        img = cv2.imread(str(sample.image_path))
        if img is None:
            features.append(None)
            labels.append(sample.class_id)
            continue
        roi_bgr, _ = detect_hand_roi(img, detector, det_cfg)
        if roi_bgr is None:
            features.append(None)
            labels.append(sample.class_id)
            continue
        vec, _ = extract_hog_features(roi_bgr, feat_cfg, visualize=False)
        features.append(vec)
        labels.append(sample.class_id)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(samples))
    return features, labels, avg_ms


def _evaluate_valid(
    model: Pipeline,
    valid_feats: list[np.ndarray | None],
    valid_labels: list[int],
    n_classes: int,
) -> tuple[float, float, int]:
    preds: list[int] = []
    failed = 0
    for feat in valid_feats:
        if feat is None:
            preds.append(-1)
            failed += 1
        else:
            preds.append(int(model.predict(feat.reshape(1, -1))[0]))
    acc = float(accuracy_score(valid_labels, preds))
    macro_f1 = float(f1_score(valid_labels, preds, labels=list(range(n_classes)), average="macro", zero_division=0))
    return acc, macro_f1, failed


def _select_svm(
    candidate_label: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    valid_feats: list[np.ndarray | None],
    valid_labels: list[int],
    n_classes: int,
    avg_ms: float,
) -> tuple[tuple[float, float], Pipeline, dict[str, Any], list[list[object]]]:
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
        acc, macro_f1, failed = _evaluate_valid(pipe, valid_feats, valid_labels, n_classes)
        rows.append([candidate_label, kernel, f"{c_val:.1f}", f"{acc:.4f}", f"{macro_f1:.4f}", failed, f"{avg_ms:.1f}"])
        if (macro_f1, acc) > best_score:
            best_score = (macro_f1, acc)
            best_model = pipe
            best_params = {"kernel": kernel, "C": c_val}

    assert best_model is not None
    return best_score, best_model, best_params, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/rps_classic"))
    parser.add_argument("--candidate", choices=("a", "b", "both"), default="both")
    args = parser.parse_args()

    log("START", f"Memulai training & seleksi model Klasik RPS (candidate={args.candidate})")
    info = load_dataset_info("rps", args.data_root)
    train_samples = load_split("rps", "train", args.data_root)
    valid_samples = load_split("rps", "valid", args.data_root)

    preproc_cfg = dict(DEFAULT_PREPROC_CONFIG)
    det_cfg = dict(DEFAULT_DETECTOR_CONFIG)
    feat_cfg = dict(DEFAULT_FEATURE_CONFIG)

    all_rows: list[list[object]] = []
    winner_score = (-1.0, -1.0)
    winner_model: Pipeline | None = None
    winner_detector: dict[str, Any] | None = None
    winner_config: dict[str, Any] = {}

    if args.candidate in ("a", "both"):
        face_cascade = load_face_cascade()
        train_feats_all, train_labels_all, _ = _extract_split_a(
            train_samples, face_cascade, preproc_cfg, feat_cfg, augment=True
        )
        x_train = np.stack([f for f in train_feats_all if f is not None])
        y_train = np.array([y for f, y in zip(train_feats_all, train_labels_all) if f is not None])
        train_failed = sum(1 for f in train_feats_all if f is None)
        log("CANDIDATE A", f"Train: {len(x_train)} sampel valid, {train_failed} gagal deteksi")

        valid_feats, valid_labels, valid_ms = _extract_split_a(
            valid_samples, face_cascade, preproc_cfg, feat_cfg, augment=False
        )
        score_a, model_a, params_a, rows_a = _select_svm(
            "A (Skin+VJ)", x_train, y_train, valid_feats, valid_labels, len(info.class_names), valid_ms
        )
        all_rows.extend(rows_a)
        if score_a > winner_score:
            winner_score = score_a
            winner_model = model_a
            winner_detector = None
            winner_config = {
                "pipeline": "skin_violajones_hog_shape_svm",
                "class_names": info.class_names,
                "preprocessing": preproc_cfg,
                "features": feat_cfg,
                "classifier": params_a,
                "valid_macro_f1": round(score_a[0], 4),
                "valid_accuracy": round(score_a[1], 4),
            }

    if args.candidate in ("b", "both"):
        log("CANDIDATE B", "Melatih detektor tangan HOG + LinearSVC pada train...")
        detector_b = train_hand_detector(train_samples, det_cfg)
        x_train_b, y_train_b = _extract_train_b(train_samples, det_cfg, feat_cfg)
        log("CANDIDATE B", f"Train gestur (bbox train + augmentasi): {len(x_train_b)} sampel")

        valid_feats_b, valid_labels_b, valid_ms_b = _extract_valid_b(
            valid_samples, detector_b, det_cfg, feat_cfg
        )
        score_b, model_b, params_b, rows_b = _select_svm(
            "B (HOG Det)", x_train_b, y_train_b, valid_feats_b, valid_labels_b, len(info.class_names), valid_ms_b
        )
        all_rows.extend(rows_b)
        if score_b > winner_score:
            winner_score = score_b
            winner_model = model_b
            winner_detector = detector_b
            winner_config = {
                "pipeline": "hog_detector_hog_svm",
                "class_names": info.class_names,
                "detector": det_cfg,
                "features": feat_cfg,
                "classifier": params_b,
                "valid_macro_f1": round(score_b[0], 4),
                "valid_accuracy": round(score_b[1], 4),
            }

    print_table(
        "Hasil Seleksi Model Klasik RPS (valid)",
        ["Candidate", "Kernel", "C", "Accuracy", "Macro F1", "Failed", "Avg ms"],
        all_rows,
    )

    assert winner_model is not None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner_model, args.output_dir / "pipeline.joblib")
    det_path = args.output_dir / "hand_detector.joblib"
    if winner_detector is not None:
        joblib.dump(winner_detector, det_path)
    elif det_path.exists():
        det_path.unlink()

    with (args.output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(winner_config, f, indent=2)

    log(
        "DONE",
        f"Pemenang: {winner_config['pipeline']} "
        f"(Acc={winner_config['valid_accuracy']:.4f}, F1={winner_config['valid_macro_f1']:.4f}) -> {args.output_dir}",
    )


if __name__ == "__main__":
    main()
