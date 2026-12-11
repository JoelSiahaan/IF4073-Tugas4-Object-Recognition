from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.feature import hog

DEFAULT_FEATURE_CONFIG: dict[str, Any] = {
    "corner_box": [0, 0, 42, 95],
    "corner_size": [32, 72],
    "corner_pixels_per_cell": [8, 8],
    "card_size": [64, 96],
    "card_pixels_per_cell": [16, 16],
    "orientations": 9,
    "cells_per_block": [2, 2],
    "red_weight": 10.0,
}


def extract_corner(warped_bgr: np.ndarray, cfg: dict[str, Any] | None = None) -> np.ndarray:
    c = {**DEFAULT_FEATURE_CONFIG, **(cfg or {})}
    x, y, w, h = (int(v) for v in c["corner_box"])
    return warped_bgr[y : y + h, x : x + w]


def _red_ratio(image_bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0]
    red = ((hue < 12) | (hue > 165)) & (hsv[..., 1] > 70) & (hsv[..., 2] > 70)
    return float(red.mean())


def _hog(gray: np.ndarray, ppc: tuple[int, int], c: dict[str, Any], visualize: bool) -> tuple[np.ndarray, np.ndarray | None]:
    cpb = tuple(int(v) for v in c["cells_per_block"])
    if visualize:
        vec, vis = hog(
            gray,
            orientations=int(c["orientations"]),
            pixels_per_cell=ppc,
            cells_per_block=cpb,
            block_norm="L2-Hys",
            visualize=True,
            feature_vector=True,
        )
        return vec, vis
    vec = hog(
        gray,
        orientations=int(c["orientations"]),
        pixels_per_cell=ppc,
        cells_per_block=cpb,
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True,
    )
    return vec, None


def _to_bgr_u8(vis: np.ndarray) -> np.ndarray:
    max_val = float(vis.max())
    vis_u8 = (vis / max_val * 255.0).astype(np.uint8) if max_val > 0 else np.zeros(vis.shape, dtype=np.uint8)
    return cv2.cvtColor(vis_u8, cv2.COLOR_GRAY2BGR)


def extract_features(
    warped_bgr: np.ndarray,
    cfg: dict[str, Any] | None = None,
    *,
    visualize: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    c = {**DEFAULT_FEATURE_CONFIG, **(cfg or {})}
    corner_bgr = extract_corner(warped_bgr, c)

    corner_gray = cv2.resize(
        cv2.cvtColor(corner_bgr, cv2.COLOR_BGR2GRAY),
        tuple(int(v) for v in c["corner_size"]),
        interpolation=cv2.INTER_AREA,
    )
    card_gray = cv2.resize(
        cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY),
        tuple(int(v) for v in c["card_size"]),
        interpolation=cv2.INTER_AREA,
    )

    corner_vec, corner_vis = _hog(corner_gray, tuple(int(v) for v in c["corner_pixels_per_cell"]), c, visualize)
    card_vec, card_vis = _hog(card_gray, tuple(int(v) for v in c["card_pixels_per_cell"]), c, visualize)

    red_w = float(c["red_weight"])
    color_vec = np.array([_red_ratio(corner_bgr) * red_w, _red_ratio(warped_bgr) * red_w], dtype=np.float32)
    vec = np.concatenate([corner_vec, card_vec, color_vec]).astype(np.float32)

    hog_vis: np.ndarray | None = None
    if visualize and corner_vis is not None and card_vis is not None:
        card_vis_bgr = _to_bgr_u8(card_vis)
        corner_vis_bgr = cv2.resize(
            _to_bgr_u8(corner_vis),
            (int(round(corner_vis.shape[1] * card_vis.shape[0] / corner_vis.shape[0])), card_vis.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        hog_vis = np.hstack([corner_vis_bgr, card_vis_bgr])

    return vec, hog_vis


def extract_corner_template(warped_bgr: np.ndarray, cfg: dict[str, Any] | None = None) -> np.ndarray:
    c = {**DEFAULT_FEATURE_CONFIG, **(cfg or {})}
    corner_bgr = extract_corner(warped_bgr, c)
    return cv2.resize(corner_bgr, tuple(int(v) for v in c["corner_size"]), interpolation=cv2.INTER_AREA).astype(np.float32)


def match_templates(corner: np.ndarray, templates: np.ndarray) -> np.ndarray:
    a = corner - corner.mean()
    t = templates - templates.mean(axis=(1, 2, 3), keepdims=True)
    num = (t * a).sum(axis=(1, 2, 3))
    den = np.sqrt((t * t).sum(axis=(1, 2, 3)) * (a * a).sum()) + 1e-6
    return num / den
