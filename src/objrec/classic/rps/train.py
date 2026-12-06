from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from objrec.classic.rps.features import DEFAULT_FEATURE_CONFIG, extract_features
from objrec.classic.rps.preprocessing import DEFAULT_PREPROC_CONFIG, extract_hand_roi, load_face_cascade
from objrec.common.dataset import Sample, load_dataset_info, load_split
from objrec.common.output import log, print_table


def _rotate(image: np.ndarray, angle: float, *, is_mask: bool = False) -> np.ndarray:
    h, w = image.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    return cv2.warpAffine(image, mat, (w, h), flags=interp, borderMode=cv2.BORDER_REPLICATE)


def _extract_split(
    samples: list[Sample],
    face_cascade: cv2.CascadeClassifier,
    preproc_cfg: dict[str, Any],
    feat_cfg: dict[str, Any],
    *,
    augment: bool,
) -> tuple[list[np.ndarray | None], list[int]]:
    features: list[np.ndarray | None] = []
    labels: list[int] = []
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
    return features, labels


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/rps_classic"))
    args = parser.parse_args()

    log("START", "Memulai training & seleksi model Klasik RPS")
    info = load_dataset_info("rps", args.data_root)
    train_samples = load_split("rps", "train", args.data_root)
    valid_samples = load_split("rps", "valid", args.data_root)

    face_cascade = load_face_cascade()
    preproc_cfg = dict(DEFAULT_PREPROC_CONFIG)
    feat_cfg = dict(DEFAULT_FEATURE_CONFIG)

    train_feats_all, train_labels_all = _extract_split(
        train_samples, face_cascade, preproc_cfg, feat_cfg, augment=True
    )
    x_train = np.stack([f for f in train_feats_all if f is not None])
    y_train = np.array([y for f, y in zip(train_feats_all, train_labels_all) if f is not None])
    train_failed = sum(1 for f in train_feats_all if f is None)
    log("CHECKPOINT 1", f"Ekstraksi train selesai: {len(x_train)} sampel valid, {train_failed} gagal deteksi")

    valid_feats, valid_labels = _extract_split(
        valid_samples, face_cascade, preproc_cfg, feat_cfg, augment=False
    )
    log("CHECKPOINT 2", f"Ekstraksi valid selesai: {len(valid_samples)} citra")

    # ponytail: grid SVM kecil dulu; tambahkan Kandidat B (HOG+SVM detector) hanya jika recall valid rendah
    candidates = [
        ("rbf", 0.5),
        ("rbf", 1.0),
        ("rbf", 5.0),
        ("rbf", 10.0),
        ("linear", 0.5),
        ("linear", 1.0),
    ]

    best_score = (-1.0, -1.0)
    best_model: Pipeline | None = None
    best_params: dict[str, Any] = {}
    rows: list[list[object]] = []

    for kernel, c_val in candidates:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel=kernel, C=c_val, probability=True, random_state=4073)),
        ])
        pipe.fit(x_train, y_train)
        acc, macro_f1, failed = _evaluate_valid(pipe, valid_feats, valid_labels, len(info.class_names))
        rows.append([kernel, f"{c_val:.1f}", f"{acc:.4f}", f"{macro_f1:.4f}", failed])
        if (macro_f1, acc) > best_score:
            best_score = (macro_f1, acc)
            best_model = pipe
            best_params = {"kernel": kernel, "C": c_val}

    print_table("Hasil Seleksi SVM Klasik RPS (valid)", ["Kernel", "C", "Accuracy", "Macro F1", "Failed"], rows)

    assert best_model is not None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, args.output_dir / "pipeline.joblib")
    config = {
        "pipeline": "skin_violajones_hog_shape_svm",
        "class_names": info.class_names,
        "preprocessing": preproc_cfg,
        "features": feat_cfg,
        "classifier": best_params,
        "valid_macro_f1": round(best_score[0], 4),
        "valid_accuracy": round(best_score[1], 4),
    }
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    log("DONE", f"Artefak Klasik RPS disimpan ke {args.output_dir}")


if __name__ == "__main__":
    main()
