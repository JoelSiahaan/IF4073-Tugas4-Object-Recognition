from __future__ import annotations

from typing import Any

import cv2
import numpy as np

DEFAULT_PREPROC_CONFIG: dict[str, Any] = {
    "max_side": 700,
    "std_ksize": 5,
    "std_max": 4.0,
    "white_s_max": 60,
    "white_v_min": 110,
    "open_ksizes": [3, 7, 11, 15],
    "close_ksize": 9,
    "min_area_ratio": 0.015,
    "min_fill_ratio": 0.82,
    "min_white_ratio": 0.35,
    "aspect_range": [1.15, 1.85],
    "warp_size": [250, 350],
}


def _resize_max_side(image_bgr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image_bgr
    scale = max_side / float(longest)
    return cv2.resize(image_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _card_masks(image_bgr: np.ndarray, c: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] <= int(c["white_s_max"])) & (hsv[..., 2] >= int(c["white_v_min"]))).astype(np.uint8) * 255

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = int(c["std_ksize"])
    mean = cv2.blur(gray, (k, k))
    std = np.sqrt(np.maximum(cv2.blur(gray * gray, (k, k)) - mean * mean, 0.0))
    smooth = (std <= float(c["std_max"])).astype(np.uint8) * 255
    return white, smooth


def _pick_card_contour(mask: np.ndarray, white: np.ndarray, c: dict[str, Any]) -> np.ndarray | None:
    h, w = mask.shape[:2]
    min_area = float(c["min_area_ratio"]) * (h * w)
    aspect_lo, aspect_hi = (float(v) for v in c["aspect_range"])

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: np.ndarray | None = None
    best_area = 0.0
    for cnt in contours:
        hull = cv2.convexHull(cnt)
        area = float(cv2.contourArea(hull))
        if area < min_area:
            continue
        _, (rw, rh), _ = cv2.minAreaRect(hull)
        if rw <= 0 or rh <= 0:
            continue
        fill = area / float(rw * rh)
        aspect = max(rw, rh) / min(rw, rh)
        if fill < float(c["min_fill_ratio"]) or not (aspect_lo <= aspect <= aspect_hi):
            continue
        hull_mask = np.zeros(mask.shape, dtype=np.uint8)
        cv2.drawContours(hull_mask, [hull], -1, 255, -1)
        if cv2.mean(white, mask=hull_mask)[0] / 255.0 < float(c["min_white_ratio"]):
            continue
        if area > best_area:
            best_area = area
            best = hull
    return best


def _card_quad(hull: np.ndarray) -> np.ndarray:
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)


def _order_portrait(pts: np.ndarray) -> np.ndarray:
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    if np.linalg.norm(pts[0] - pts[1]) > np.linalg.norm(pts[1] - pts[2]):
        pts = np.roll(pts, -1, axis=0)
    return pts


def extract_card(
    image_bgr: np.ndarray,
    cfg: dict[str, Any] | None = None,
) -> tuple[np.ndarray | None, dict[str, np.ndarray]]:
    c = {**DEFAULT_PREPROC_CONFIG, **(cfg or {})}
    resized = _resize_max_side(image_bgr, int(c["max_side"]))
    white, smooth = _card_masks(resized, c)
    white_smooth = cv2.bitwise_and(white, smooth)

    intermediates: dict[str, np.ndarray] = {
        "white_smooth_mask": cv2.cvtColor(white_smooth, cv2.COLOR_GRAY2BGR),
    }

    close_k = int(c["close_ksize"])
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    hull: np.ndarray | None = None
    for base in (white_smooth, white):
        for open_k in c["open_ksizes"]:
            open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(open_k), int(open_k)))
            cleaned = cv2.morphologyEx(base, cv2.MORPH_OPEN, open_kernel)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel)
            hull = _pick_card_contour(cleaned, white, c)
            if hull is not None:
                intermediates["card_mask"] = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)
                break
        if hull is not None:
            break

    if hull is None:
        return None, intermediates

    quad = _order_portrait(_card_quad(hull))
    warp_w, warp_h = (int(v) for v in c["warp_size"])
    dst = np.array([[0, 0], [warp_w - 1, 0], [warp_w - 1, warp_h - 1], [0, warp_h - 1]], dtype=np.float32)
    warped = cv2.warpPerspective(resized, cv2.getPerspectiveTransform(quad, dst), (warp_w, warp_h))

    overlay = resized.copy()
    cv2.polylines(overlay, [quad.astype(np.int32)], True, (0, 255, 0), 3)
    cv2.circle(overlay, tuple(int(v) for v in quad[0]), 8, (0, 0, 255), -1)
    intermediates["card_contour"] = overlay
    intermediates["warped_card"] = warped

    return warped, intermediates
