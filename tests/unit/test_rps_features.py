from __future__ import annotations

import cv2
import numpy as np

from objrec.classic.rps.features import extract_features
from objrec.common.output import log


def main() -> None:
    log("START", "Unit test classic/rps/features.py")

    roi_bgr = np.zeros((128, 128, 3), dtype=np.uint8)
    roi_mask = np.zeros((128, 128), dtype=np.uint8)
    cv2.circle(roi_bgr, (64, 64), 35, (150, 180, 210), -1)
    cv2.circle(roi_mask, (64, 64), 35, 255, -1)

    feat_a, hog_vis = extract_features(roi_bgr, roi_mask, visualize=True)
    feat_b, no_vis = extract_features(roi_bgr, roi_mask, visualize=False)
    assert feat_a.ndim == 1 and feat_a.size > 11
    assert np.allclose(feat_a, feat_b)
    assert np.all(np.isfinite(feat_a))
    assert hog_vis is not None and hog_vis.shape == (128, 128, 3)
    assert no_vis is None
    log("CHECKPOINT 1", f"Ekstraksi HOG + bentuk konsisten (dimensi={feat_a.size})")

    empty_mask = np.zeros((128, 128), dtype=np.uint8)
    feat_empty, _ = extract_features(roi_bgr, empty_mask, visualize=False)
    assert feat_empty.shape == feat_a.shape
    assert np.all(np.isfinite(feat_empty))
    log("DONE", "Unit test classic/rps/features.py lulus")


if __name__ == "__main__":
    main()
