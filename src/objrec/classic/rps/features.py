from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.feature import hog

DEFAULT_FEATURE_CONFIG: dict[str, Any] = {
    "orientations": 9,
    "pixels_per_cell": [16, 16],
    "cells_per_block": [2, 2],
}


def _shape_features(roi_mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(11, dtype=np.float32)

    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    _, _, bw, bh = cv2.boundingRect(cnt)
    extent = area / float(bw * bh) if bw > 0 and bh > 0 else 0.0
    aspect_ratio = float(bw) / float(bh) if bh > 0 else 0.0

    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / hull_area if hull_area > 0 else 0.0

    moments = cv2.moments(cnt)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = -np.sign(hu) * np.log10(np.clip(np.abs(hu), 1e-12, None))

    defect_count = 0.0
    if len(cnt) >= 4:
        hull_idx = cv2.convexHull(cnt, returnPoints=False)
        if hull_idx is not None and len(hull_idx) >= 3:
            try:
                defects = cv2.convexityDefects(cnt, hull_idx)
            except cv2.error:
                defects = None
            if defects is not None:
                for i in range(defects.shape[0]):
                    s, e, f, depth = defects[i, 0]
                    if depth < 1000:
                        continue
                    start, end, far = cnt[s][0], cnt[e][0], cnt[f][0]
                    a = float(np.linalg.norm(end - start))
                    b = float(np.linalg.norm(far - start))
                    c_len = float(np.linalg.norm(end - far))
                    if b * c_len <= 1e-6:
                        continue
                    cos_val = np.clip((b * b + c_len * c_len - a * a) / (2.0 * b * c_len), -1.0, 1.0)
                    if np.degrees(np.arccos(cos_val)) < 90.0:
                        defect_count += 1.0

    return np.concatenate(
        [hu_log.astype(np.float32), np.array([solidity, extent, aspect_ratio, defect_count], dtype=np.float32)]
    )


def extract_hog_features(
    roi_bgr: np.ndarray,
    cfg: dict[str, Any] | None = None,
    *,
    visualize: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    c = {**DEFAULT_FEATURE_CONFIG, **(cfg or {})}
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    ppc = tuple(int(v) for v in c["pixels_per_cell"])
    cpb = tuple(int(v) for v in c["cells_per_block"])

    if visualize:
        hog_vec, hog_img = hog(
            gray,
            orientations=int(c["orientations"]),
            pixels_per_cell=ppc,
            cells_per_block=cpb,
            block_norm="L2-Hys",
            visualize=True,
            feature_vector=True,
        )
        max_val = float(hog_img.max())
        vis_u8 = (hog_img / max_val * 255.0).astype(np.uint8) if max_val > 0 else np.zeros_like(gray)
        hog_vis: np.ndarray | None = cv2.cvtColor(vis_u8, cv2.COLOR_GRAY2BGR)
    else:
        hog_vec = hog(
            gray,
            orientations=int(c["orientations"]),
            pixels_per_cell=ppc,
            cells_per_block=cpb,
            block_norm="L2-Hys",
            visualize=False,
            feature_vector=True,
        )
        hog_vis = None

    return hog_vec.astype(np.float32), hog_vis


def extract_features(
    roi_bgr: np.ndarray,
    roi_mask: np.ndarray,
    cfg: dict[str, Any] | None = None,
    *,
    visualize: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    hog_vec, hog_vis = extract_hog_features(roi_bgr, cfg, visualize=visualize)
    shape_vec = _shape_features(roi_mask)
    return np.concatenate([hog_vec, shape_vec]), hog_vis
