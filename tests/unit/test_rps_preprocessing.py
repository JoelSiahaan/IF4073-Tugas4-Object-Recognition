from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from objrec.classic.rps.preprocessing import extract_hand_roi, load_face_cascade
from objrec.common.dataset import load_split
from objrec.common.output import log


def main() -> None:
    data_root = Path("data")
    log("START", "Unit test classic/rps/preprocessing.py")

    cascade = load_face_cascade()
    assert not cascade.empty()
    log("CHECKPOINT 1", "Haar cascade Viola-Jones berhasil dimuat")

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    roi_bgr, roi_mask, inter = extract_hand_roi(blank, cascade)
    assert roi_bgr is None and roi_mask is None
    assert "skin_mask" in inter and "face_removed_mask" in inter
    log("CHECKPOINT 2", "Citra kosong aman mengembalikan roi=None")

    samples = load_split("rps", "train", data_root)[:5]
    detected = 0
    for sample in samples:
        img = cv2.imread(str(sample.image_path))
        assert img is not None
        roi_bgr, roi_mask, inter = extract_hand_roi(img, cascade)
        assert "skin_mask" in inter and "face_removed_mask" in inter
        if roi_bgr is not None and roi_mask is not None:
            assert roi_bgr.shape == (128, 128, 3)
            assert roi_mask.shape == (128, 128)
            assert "hand_roi" in inter
            detected += 1

    assert detected > 0, "Tidak ada tangan terdeteksi pada 5 sampel awal train"
    log("DONE", f"Unit test preprocessing lulus ({detected}/5 sampel terdeteksi)")


if __name__ == "__main__":
    main()
