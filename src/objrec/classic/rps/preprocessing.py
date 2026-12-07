from __future__ import annotations

from typing import Any

import cv2
import numpy as np

DEFAULT_PREPROC_CONFIG: dict[str, Any] = {
    "max_side": 640,
    "blur_ksize": 5,
    "ycrcb_lower": [0, 133, 77],
    "ycrcb_upper": [255, 173, 127],
    "hsv_lower1": [0, 20, 50],
    "hsv_upper1": [25, 255, 255],
    "hsv_lower2": [160, 20, 50],
    "hsv_upper2": [180, 255, 255],
    "morph_ksize": 5,
    "min_area_ratio": 0.008,
    "roi_size": 128,
    "roi_pad_ratio": 0.12,
    "face_pad_x": 0.15,
    "face_pad_top": 0.20,
    "face_pad_bottom": 0.60,
}


def load_face_cascade() -> cv2.CascadeClassifier:
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise RuntimeError(f"Haar cascade tidak dapat dimuat: {path}")
    return cascade


def _resize_max_side(image_bgr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image_bgr
    scale = max_side / float(longest)
    return cv2.resize(image_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


def extract_hand_roi(
    image_bgr: np.ndarray,
    face_cascade: cv2.CascadeClassifier | None,
    cfg: dict[str, Any] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, np.ndarray]]:
    c = {**DEFAULT_PREPROC_CONFIG, **(cfg or {})}
    resized = _resize_max_side(image_bgr, int(c["max_side"]))
    h, w = resized.shape[:2]

    ksize = int(c["blur_ksize"])
    blurred = cv2.GaussianBlur(resized, (ksize, ksize), 0)

    ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
    mask_ycrcb = cv2.inRange(
        ycrcb,
        np.array(c["ycrcb_lower"], dtype=np.uint8),
        np.array(c["ycrcb_upper"], dtype=np.uint8),
    )

    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask_hsv1 = cv2.inRange(
        hsv,
        np.array(c["hsv_lower1"], dtype=np.uint8),
        np.array(c["hsv_upper1"], dtype=np.uint8),
    )
    mask_hsv2 = cv2.inRange(
        hsv,
        np.array(c["hsv_lower2"], dtype=np.uint8),
        np.array(c["hsv_upper2"], dtype=np.uint8),
    )
    skin_mask = cv2.bitwise_and(mask_ycrcb, cv2.bitwise_or(mask_hsv1, mask_hsv2))

    cleaned = skin_mask.copy()
    if face_cascade is not None:
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        for fx, fy, fw, fh in faces:
            x1 = max(0, int(fx - fw * float(c["face_pad_x"])))
            y1 = max(0, int(fy - fh * float(c["face_pad_top"])))
            x2 = min(w, int(fx + fw * (1.0 + float(c["face_pad_x"]))))
            y2 = min(h, int(fy + fh * (1.0 + float(c["face_pad_bottom"]))))
            cleaned[y1:y2, x1:x2] = 0

    mk = int(c["morph_ksize"])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)

    intermediates: dict[str, np.ndarray] = {
        "skin_mask": cv2.cvtColor(skin_mask, cv2.COLOR_GRAY2BGR),
        "face_removed_mask": cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR),
    }

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = float(c["min_area_ratio"]) * (h * w)
    valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= min_area]
    if not valid_contours:
        return None, None, intermediates

    largest = max(valid_contours, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(largest)
    pad = int(round(max(bw, bh) * float(c["roi_pad_ratio"])))
    x1 = max(0, bx - pad)
    y1 = max(0, by - pad)
    x2 = min(w, bx + bw + pad)
    y2 = min(h, by + bh + pad)

    roi_size = int(c["roi_size"])
    roi_bgr = cv2.resize(resized[y1:y2, x1:x2], (roi_size, roi_size), interpolation=cv2.INTER_AREA)
    roi_mask = cv2.resize(cleaned[y1:y2, x1:x2], (roi_size, roi_size), interpolation=cv2.INTER_NEAREST)

    overlay = resized.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
    intermediates["hand_roi"] = overlay

    return roi_bgr, roi_mask, intermediates
