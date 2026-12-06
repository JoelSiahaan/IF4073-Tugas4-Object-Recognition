from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from objrec.common.dataset import load_split
from objrec.common.output import log
from objrec.realtime import RealtimeDetector
from objrec.realtime.qt_worker import CameraWorker


def main() -> None:
    model_dir = Path("models/yolo")
    data_root = Path("data")
    log("START", "Integration test RealtimeDetector & CameraWorker")

    worker = CameraWorker(problem="rps", camera_index=0, model_dir=model_dir)
    worker.set_problem("cards")
    log("CHECKPOINT 1", "CameraWorker PySide6 dapat diinisialisasi dan diganti mode")

    rps_w = model_dir / "rps_best.pt"
    cards_w = model_dir / "cards_best.pt"
    if not rps_w.exists():
        log("SKIP", f"RealtimeDetector(rps) dilewati: {rps_w} belum ada")
        return

    rps_img = cv2.imread(str(load_split("rps", "valid", data_root)[0].image_path))
    assert rps_img is not None
    det = RealtimeDetector(problem="rps", model_dir=model_dir)
    ann_rps, boxes_rps, fps_rps = det.process_frame(rps_img)
    assert isinstance(ann_rps, np.ndarray) and ann_rps.shape == rps_img.shape and fps_rps >= 0.0
    log("CHECKPOINT 2", f"RealtimeDetector(rps) OK: {len(boxes_rps)} deteksi")

    if not cards_w.exists():
        log("SKIP", f"RealtimeDetector(cards) dilewati: {cards_w} belum ada")
        return

    card_img = cv2.imread(str(load_split("cards", "valid", data_root)[0].image_path))
    assert card_img is not None
    det.set_problem("cards")
    ann_card, boxes_card, fps_card = det.process_frame(card_img)
    assert isinstance(ann_card, np.ndarray) and ann_card.shape == card_img.shape and fps_card >= 0.0
    log("DONE", f"RealtimeDetector switch ke cards OK: {len(boxes_card)} deteksi")


if __name__ == "__main__":
    main()
