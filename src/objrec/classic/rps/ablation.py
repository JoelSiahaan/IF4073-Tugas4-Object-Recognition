from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from objrec.classic.rps.features import DEFAULT_FEATURE_CONFIG, extract_features, extract_hog_features
from objrec.classic.rps.preprocessing import DEFAULT_PREPROC_CONFIG, extract_hand_roi, load_face_cascade
from objrec.common.dataset import Sample, load_dataset_info, load_split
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


def _extract_rois(
    samples: list[Sample],
    face_cascade: cv2.CascadeClassifier | None,
    preproc_cfg: dict[str, Any],
    *,
    augment: bool,
) -> tuple[list[tuple[np.ndarray, np.ndarray] | None], list[int], float]:
    rois: list[tuple[np.ndarray, np.ndarray] | None] = []
    labels: list[int] = []
    t0 = time.perf_counter()
    for sample in samples:
        img = cv2.imread(str(sample.image_path))
        if img is None:
            rois.append(None)
            labels.append(sample.class_id)
            continue
        roi_bgr, roi_mask, _ = extract_hand_roi(img, face_cascade, preproc_cfg)
        if roi_bgr is None or roi_mask is None:
            rois.append(None)
            labels.append(sample.class_id)
            continue
        rois.append((roi_bgr, roi_mask))
        labels.append(sample.class_id)
        if augment:
            for aug_bgr, aug_mask in (
                (cv2.flip(roi_bgr, 1), cv2.flip(roi_mask, 1)),
                (_rotate(roi_bgr, -10.0), _rotate(roi_mask, -10.0, is_mask=True)),
                (_rotate(roi_bgr, 10.0), _rotate(roi_mask, 10.0, is_mask=True)),
            ):
                rois.append((aug_bgr, aug_mask))
                labels.append(sample.class_id)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(samples))
    return rois, labels, avg_ms


def _lbp_features(roi_bgr: np.ndarray, grid: int = 4) -> np.ndarray:
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    h, w = lbp.shape
    ch, cw = h // grid, w // grid
    n_bins = 10
    parts: list[np.ndarray] = []
    for r in range(grid):
        for c in range(grid):
            cell = lbp[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            hist, _ = np.histogram(cell.ravel(), bins=n_bins, range=(0, n_bins))
            hist_f = hist.astype(np.float32)
            norm = float(np.linalg.norm(hist_f))
            parts.append(hist_f / norm if norm > 0 else hist_f)
    return np.concatenate(parts)


def _fit_sift_codebook(
    train_rois: list[tuple[np.ndarray, np.ndarray] | None],
    sift: cv2.SIFT,
    n_clusters: int = 64,
) -> MiniBatchKMeans:
    descs: list[np.ndarray] = []
    for item in train_rois:
        if item is None:
            continue
        gray = cv2.cvtColor(item[0], cv2.COLOR_BGR2GRAY)
        _, desc = sift.detectAndCompute(gray, None)
        if desc is not None and len(desc) > 0:
            descs.append(desc)
    stacked = np.vstack(descs).astype(np.float32)
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=4073, batch_size=1024, n_init="auto")
    kmeans.fit(stacked)
    return kmeans


def _sift_bovw_features(roi_bgr: np.ndarray, sift: cv2.SIFT, codebook: MiniBatchKMeans) -> np.ndarray:
    n_clusters = int(codebook.n_clusters)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    _, desc = sift.detectAndCompute(gray, None)
    if desc is None or len(desc) == 0:
        return np.zeros(n_clusters, dtype=np.float32)
    words = codebook.predict(desc.astype(np.float32))
    hist = np.bincount(words, minlength=n_clusters).astype(np.float32)
    norm = float(np.linalg.norm(hist))
    return hist / norm if norm > 0 else hist


def _featurize(
    rois: list[tuple[np.ndarray, np.ndarray] | None],
    method: str,
    feat_cfg: dict[str, Any],
    sift: cv2.SIFT | None = None,
    codebook: MiniBatchKMeans | None = None,
) -> tuple[list[np.ndarray | None], float]:
    out: list[np.ndarray | None] = []
    t0 = time.perf_counter()
    for item in rois:
        if item is None:
            out.append(None)
            continue
        roi_bgr, roi_mask = item
        if method == "HOG":
            vec, _ = extract_hog_features(roi_bgr, feat_cfg, visualize=False)
        elif method == "HOG+Shape":
            vec, _ = extract_features(roi_bgr, roi_mask, feat_cfg, visualize=False)
        elif method == "LBP":
            vec = _lbp_features(roi_bgr)
        elif method == "SIFT (BoVW)":
            assert sift is not None and codebook is not None
            vec = _sift_bovw_features(roi_bgr, sift, codebook)
        else:
            raise ValueError(f"Metode tidak dikenal: {method}")
        out.append(vec)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(rois))
    return out, avg_ms


def _best_svm(
    train_feats: list[np.ndarray | None],
    train_labels: list[int],
    valid_feats: list[np.ndarray | None],
    valid_labels: list[int],
    n_classes: int,
) -> tuple[str, float, float, float, int]:
    x_train = np.stack([f for f in train_feats if f is not None])
    y_train = np.array([y for f, y in zip(train_feats, train_labels) if f is not None])

    best = ("", 0.0, -1.0, -1.0, 0)
    for kernel, c_val in SVM_GRID:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel=kernel, C=c_val, random_state=4073)),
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
        acc = float(accuracy_score(valid_labels, preds))
        macro_f1 = float(f1_score(valid_labels, preds, labels=list(range(n_classes)), average="macro", zero_division=0))
        if (macro_f1, acc) > (best[3], best[2]):
            best = (kernel, c_val, acc, macro_f1, failed)
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()

    log("START", "Eksperimen Ablation Apple-to-Apple Klasik RPS (valid)")
    info = load_dataset_info("rps", args.data_root)
    train_samples = load_split("rps", "train", args.data_root)
    valid_samples = load_split("rps", "valid", args.data_root)
    n_classes = len(info.class_names)

    preproc_cfg = dict(DEFAULT_PREPROC_CONFIG)
    feat_cfg = dict(DEFAULT_FEATURE_CONFIG)
    cascade = load_face_cascade()

    # ROI identical untuk Eksperimen 1 (max_side=640, Skin+VJ, ROI 128x128)
    train_rois_vj, train_y_vj, _ = _extract_rois(train_samples, cascade, preproc_cfg, augment=True)
    valid_rois_vj, valid_y_vj, preproc_vj_ms = _extract_rois(valid_samples, cascade, preproc_cfg, augment=False)
    log("CHECKPOINT 1", f"ROI Skin+VJ selesai (valid preproc avg={preproc_vj_ms:.1f} ms)")

    sift = cv2.SIFT_create()
    codebook = _fit_sift_codebook(train_rois_vj, sift, n_clusters=64)

    exp1_methods = ["SIFT (BoVW)", "LBP", "HOG", "HOG+Shape"]
    exp1_rows: list[list[object]] = []
    best_exp1_name = ""
    best_exp1_score = (-1.0, -1.0)

    for name in exp1_methods:
        tr_f, _ = _featurize(train_rois_vj, name, feat_cfg, sift=sift, codebook=codebook)
        va_f, feat_ms = _featurize(valid_rois_vj, name, feat_cfg, sift=sift, codebook=codebook)
        kernel, c_val, acc, macro_f1, failed = _best_svm(tr_f, train_y_vj, va_f, valid_y_vj, n_classes)
        dim = int(tr_f[0].shape[0]) if tr_f[0] is not None else 0
        exp1_rows.append([
            name,
            dim,
            f"{kernel} C={c_val:.1f}",
            f"{acc:.4f}",
            f"{macro_f1:.4f}",
            failed,
            f"{preproc_vj_ms + feat_ms:.1f}",
        ])
        if name in ("SIFT (BoVW)", "LBP", "HOG") and (macro_f1, acc) > best_exp1_score:
            best_exp1_score = (macro_f1, acc)
            best_exp1_name = name

    print_table(
        "Eksperimen 1: SIFT vs LBP vs HOG (ROI Skin+VJ 128x128 Identik, valid)",
        ["Descriptor", "Dim", "Best SVM", "Accuracy", "Macro F1", "Failed", "Avg ms"],
        exp1_rows,
    )

    # Eksperimen 2: Tanpa VJ vs Dengan VJ menggunakan pemenang Eksperimen 1 (dan +Shape)
    train_rois_novj, train_y_novj, _ = _extract_rois(train_samples, None, preproc_cfg, augment=True)
    valid_rois_novj, valid_y_novj, preproc_novj_ms = _extract_rois(valid_samples, None, preproc_cfg, augment=False)
    log("CHECKPOINT 2", f"ROI Skin tanpa VJ selesai (valid preproc avg={preproc_novj_ms:.1f} ms)")

    exp2_rows: list[list[object]] = []
    for desc_name in (best_exp1_name, "HOG+Shape"):
        for label, tr_rois, tr_y, va_rois, va_y, p_ms in (
            (f"{desc_name} (Tanpa VJ)", train_rois_novj, train_y_novj, valid_rois_novj, valid_y_novj, preproc_novj_ms),
            (f"{desc_name} (Dengan VJ)", train_rois_vj, train_y_vj, valid_rois_vj, valid_y_vj, preproc_vj_ms),
        ):
            cb = _fit_sift_codebook(tr_rois, sift, n_clusters=64) if desc_name == "SIFT (BoVW)" else codebook
            tr_f, _ = _featurize(tr_rois, desc_name, feat_cfg, sift=sift, codebook=cb)
            va_f, f_ms = _featurize(va_rois, desc_name, feat_cfg, sift=sift, codebook=cb)
            kernel, c_val, acc, macro_f1, failed = _best_svm(tr_f, tr_y, va_f, va_y, n_classes)
            exp2_rows.append([
                label,
                f"{kernel} C={c_val:.1f}",
                f"{acc:.4f}",
                f"{macro_f1:.4f}",
                failed,
                f"{p_ms + f_ms:.1f}",
            ])

    print_table(
        f"Eksperimen 2: Tanpa VJ vs Dengan VJ (Pemenang Exp 1: {best_exp1_name}, max_side=640, valid)",
        ["Konfigurasi", "Best SVM", "Accuracy", "Macro F1", "Failed", "Avg ms"],
        exp2_rows,
    )
    log("DONE", f"Ablation selesai. Pemenang deskriptor Exp 1: {best_exp1_name}")


if __name__ == "__main__":
    main()
