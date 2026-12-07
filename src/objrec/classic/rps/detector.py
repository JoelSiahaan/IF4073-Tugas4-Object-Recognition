from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from skimage.feature import hog
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from objrec.classic.rps.preprocessing import _resize_max_side, load_face_cascade
from objrec.common.dataset import Sample, yolo_to_xyxy
from objrec.common.output import log

DEFAULT_DETECTOR_CONFIG: dict[str, Any] = {
    "max_side": 320,
    "win_size": 64,
    "orientations": 9,
    "pixels_per_cell": 8,
    "cells_per_block": 2,
    "scales": [1.25, 1.0, 0.8, 0.64, 0.5, 0.38, 0.3],
    "score_threshold": 0.0,
    "nms_iou": 0.3,
    "roi_size": 128,
    "roi_pad_ratio": 0.10,
}


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter) / float(denom) if denom > 0 else 0.0


def _nms(
    detections: list[tuple[float, int, int, int, int]],
    iou_thresh: float,
) -> list[tuple[float, int, int, int, int]]:
    ordered = sorted(detections, key=lambda d: d[0], reverse=True)
    kept: list[tuple[float, int, int, int, int]] = []
    for det in ordered:
        box = det[1:]
        if all(_iou(box, k[1:]) < iou_thresh for k in kept):
            kept.append(det)
    return kept


def _patch_hog(gray_patch: np.ndarray, c: dict[str, Any]) -> np.ndarray:
    win_size = int(c["win_size"])
    ppc = int(c["pixels_per_cell"])
    cpb = int(c["cells_per_block"])
    resized = cv2.resize(gray_patch, (win_size, win_size), interpolation=cv2.INTER_AREA)
    vec = hog(
        resized,
        orientations=int(c["orientations"]),
        pixels_per_cell=(ppc, ppc),
        cells_per_block=(cpb, cpb),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return vec.astype(np.float32)


def _fold_linear_pipeline(pipe: Pipeline) -> dict[str, Any]:
    scaler: StandardScaler = pipe.named_steps["scaler"]
    clf: LinearSVC = pipe.named_steps["clf"]
    scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
    w = clf.coef_[0] / scale
    b = float(clf.intercept_[0] - np.dot(w, scaler.mean_))
    return {"w": w.astype(np.float32), "b": b}


def _scan_windows(
    gray: np.ndarray,
    detector: dict[str, Any],
    c: dict[str, Any],
    *,
    min_score: float,
) -> list[tuple[float, int, int, int, int]]:
    h, w_img = gray.shape[:2]
    win_size = int(c["win_size"])
    ppc = int(c["pixels_per_cell"])
    cpb = int(c["cells_per_block"])
    ori = int(c["orientations"])
    win_blocks = win_size // ppc - cpb + 1
    feat_dim = win_blocks * win_blocks * cpb * cpb * ori

    weights = detector["w"]
    bias = float(detector["b"])
    detections: list[tuple[float, int, int, int, int]] = []

    for scale in c["scales"]:
        scale_f = float(scale)
        sh, sw = int(round(h * scale_f)), int(round(w_img * scale_f))
        if sh < win_size or sw < win_size:
            continue
        interp = cv2.INTER_AREA if scale_f < 1.0 else cv2.INTER_LINEAR
        scaled = cv2.resize(gray, (sw, sh), interpolation=interp)
        blocks = hog(
            scaled,
            orientations=ori,
            pixels_per_cell=(ppc, ppc),
            cells_per_block=(cpb, cpb),
            block_norm="L2-Hys",
            feature_vector=False,
        )
        if blocks.shape[0] < win_blocks or blocks.shape[1] < win_blocks:
            continue

        win_view = sliding_window_view(blocks, (win_blocks, win_blocks), axis=(0, 1))
        out_y, out_x = win_view.shape[:2]
        flat = win_view.transpose(0, 1, 5, 6, 2, 3, 4).reshape(-1, feat_dim).astype(np.float32, copy=False)
        scores = flat @ weights + bias

        hits = np.flatnonzero(scores >= min_score)
        for idx in hits:
            iy, ix = divmod(int(idx), out_x)
            x1 = max(0, int(round((ix * ppc) / scale_f)))
            y1 = max(0, int(round((iy * ppc) / scale_f)))
            x2 = min(w_img, int(round((ix * ppc + win_size) / scale_f)))
            y2 = min(h, int(round((iy * ppc + win_size) / scale_f)))
            if x2 > x1 and y2 > y1:
                detections.append((float(scores[idx]), x1, y1, x2, y2))

    return detections


def train_hand_detector(
    train_samples: list[Sample],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    c = {**DEFAULT_DETECTOR_CONFIG, **(cfg or {})}
    max_side = int(c["max_side"])
    rng = np.random.default_rng(4073)
    face_cascade = load_face_cascade()

    pos_feats: list[np.ndarray] = []
    neg_feats: list[np.ndarray] = []
    cached_train: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []

    for sample in train_samples:
        img = cv2.imread(str(sample.image_path))
        if img is None:
            continue
        resized = _resize_max_side(img, max_side)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        gt = yolo_to_xyxy(sample.bbox_xywh_norm, w, h)
        x1, y1, x2, y2 = gt
        if x2 <= x1 or y2 <= y1:
            continue

        cached_train.append((gray, gt))
        crop = gray[y1:y2, x1:x2]
        pos_feats.append(_patch_hog(crop, c))
        pos_feats.append(_patch_hog(cv2.flip(crop, 1), c))

        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
        for fx, fy, fw, fh in faces:
            fbox = (int(fx), int(fy), int(fx + fw), int(fy + fh))
            if _iou(fbox, gt) < 0.15:
                neg_feats.append(_patch_hog(gray[fbox[1] : fbox[3], fbox[0] : fbox[2]], c))

        collected = 0
        min_dim = min(h, w)
        max_patch = max(49, min(min_dim, 180))
        for _ in range(40):
            if collected >= 8:
                break
            side = int(rng.integers(48, max_patch))
            if w <= side or h <= side:
                continue
            nx1 = int(rng.integers(0, w - side))
            ny1 = int(rng.integers(0, h - side))
            nbox = (nx1, ny1, nx1 + side, ny1 + side)
            if _iou(nbox, gt) < 0.15:
                neg_feats.append(_patch_hog(gray[ny1 : ny1 + side, nx1 : nx1 + side], c))
                collected += 1

    log("DETECTOR", f"Stage 1 sampel: {len(pos_feats)} positif, {len(neg_feats)} negatif")
    x1_arr = np.stack(pos_feats + neg_feats)
    y1_arr = np.array([1] * len(pos_feats) + [0] * len(neg_feats), dtype=np.int32)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearSVC(C=0.1, class_weight="balanced", max_iter=5000, random_state=4073)),
    ])
    pipe.fit(x1_arr, y1_arr)
    stage1 = _fold_linear_pipeline(pipe)

    hard_negs: list[np.ndarray] = []
    for gray, gt in cached_train:
        dets = _nms(_scan_windows(gray, stage1, c, min_score=0.0), float(c["nms_iou"]))
        added = 0
        for _, bx1, by1, bx2, by2 in dets:
            if added >= 5:
                break
            if _iou((bx1, by1, bx2, by2), gt) < 0.20:
                hard_negs.append(_patch_hog(gray[by1:by2, bx1:bx2], c))
                added += 1

    log("DETECTOR", f"Hard-negative mining selesai: +{len(hard_negs)} hard negatives")
    if hard_negs:
        x2_arr = np.stack(pos_feats + neg_feats + hard_negs)
        y2_arr = np.array([1] * len(pos_feats) + [0] * (len(neg_feats) + len(hard_negs)), dtype=np.int32)
        pipe.fit(x2_arr, y2_arr)

    return _fold_linear_pipeline(pipe)


def detect_hand_roi(
    image_bgr: np.ndarray,
    detector: dict[str, Any],
    cfg: dict[str, Any] | None = None,
) -> tuple[np.ndarray | None, dict[str, np.ndarray]]:
    c = {**DEFAULT_DETECTOR_CONFIG, **(cfg or {})}
    resized = _resize_max_side(image_bgr, int(c["max_side"]))
    h, w = resized.shape[:2]
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    cand_vis = resized.copy()
    if float(gray.std()) < 1.0:
        return None, {"candidate_windows": cand_vis}

    dets = _scan_windows(gray, detector, c, min_score=float(c["score_threshold"]))
    kept = _nms(dets, float(c["nms_iou"]))

    for score, x1, y1, x2, y2 in kept[:5]:
        cv2.rectangle(cand_vis, (x1, y1), (x2, y2), (0, 200, 255), 1)
        cv2.putText(
            cand_vis,
            f"{score:.2f}",
            (x1, max(12, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 200, 255),
            1,
            cv2.LINE_AA,
        )

    intermediates: dict[str, np.ndarray] = {"candidate_windows": cand_vis}
    if not kept:
        return None, intermediates

    _, bx1, by1, bx2, by2 = kept[0]
    bw, bh = bx2 - bx1, by2 - by1
    pad = int(round(max(bw, bh) * float(c["roi_pad_ratio"])))
    x1 = max(0, bx1 - pad)
    y1 = max(0, by1 - pad)
    x2 = min(w, bx2 + pad)
    y2 = min(h, by2 + pad)

    roi_size = int(c["roi_size"])
    roi_bgr = cv2.resize(resized[y1:y2, x1:x2], (roi_size, roi_size), interpolation=cv2.INTER_AREA)

    overlay = resized.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
    intermediates["hand_roi"] = overlay
    return roi_bgr, intermediates
