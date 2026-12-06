from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from objrec.common.dataset import load_split
from objrec.common.output import log, print_table
from objrec.common.timing import timed_predict


def main() -> None:
    data_root = Path("data")
    log("START", "E2E test pipeline pengenalan objek (Klasik RPS, YOLO RPS, YOLO Cards, Real-Time)")

    rps_sample = load_split("rps", "valid", data_root)[0]
    card_sample = load_split("cards", "valid", data_root)[0]
    rps_img = cv2.imread(str(rps_sample.image_path))
    card_img = cv2.imread(str(card_sample.image_path))
    assert rps_img is not None and card_img is not None

    summary_rows: list[list[object]] = []

    if Path("models/rps_classic/pipeline.joblib").exists():
        from objrec.classic.rps import RpsClassicRecognizer

        rec = RpsClassicRecognizer()
        res = timed_predict(rec, rps_img)
        assert res.elapsed_ms > 0 and "skin_mask" in res.intermediates
        summary_rows.append(["rps / classic", "PASS", rps_sample.label, res.label or "None", f"{res.elapsed_ms:.1f}"])
    else:
        log("SKIP", "rps / classic dilewati: models/rps_classic/pipeline.joblib belum ada")
        summary_rows.append(["rps / classic", "SKIP", rps_sample.label, "-", "-"])
    log("CHECKPOINT 1", "Tahap Klasik RPS selesai")

    if Path("models/yolo/rps_best.pt").exists():
        from objrec.yolo import YoloRecognizer

        rec = YoloRecognizer("rps")
        res = timed_predict(rec, rps_img)
        assert res.elapsed_ms > 0
        summary_rows.append(["rps / yolo", "PASS", rps_sample.label, res.label or "None", f"{res.elapsed_ms:.1f}"])
    else:
        log("SKIP", "rps / yolo dilewati: models/yolo/rps_best.pt belum ada")
        summary_rows.append(["rps / yolo", "SKIP", rps_sample.label, "-", "-"])
    log("CHECKPOINT 2", "Tahap YOLO RPS selesai")

    if Path("models/yolo/cards_best.pt").exists():
        from objrec.yolo import YoloRecognizer

        rec = YoloRecognizer("cards")
        res = timed_predict(rec, card_img)
        assert res.elapsed_ms > 0
        summary_rows.append(["cards / yolo", "PASS", card_sample.label, res.label or "None", f"{res.elapsed_ms:.1f}"])
    else:
        log("SKIP", "cards / yolo dilewati: models/yolo/cards_best.pt belum ada")
        summary_rows.append(["cards / yolo", "SKIP", card_sample.label, "-", "-"])
    log("CHECKPOINT 3", "Tahap YOLO Cards selesai")

    if Path("models/yolo/rps_best.pt").exists() and Path("models/yolo/cards_best.pt").exists():
        from objrec.realtime import RealtimeDetector

        det = RealtimeDetector("rps")
        ann1, boxes1, _ = det.process_frame(rps_img)
        det.set_problem("cards")
        ann2, boxes2, _ = det.process_frame(card_img)
        assert isinstance(ann1, np.ndarray) and ann1.shape == rps_img.shape
        assert isinstance(ann2, np.ndarray) and ann2.shape == card_img.shape
        summary_rows.append(["realtime (rps+cards)", "PASS", "-", f"{len(boxes1)}/{len(boxes2)} det", "-"])
    else:
        log("SKIP", "realtime (rps+cards) dilewati: bobot YOLO belum lengkap di models/yolo/")
        summary_rows.append(["realtime (rps+cards)", "SKIP", "-", "-", "-"])

    print_table("Ringkasan E2E Pipeline", ["Komponen", "Status", "True", "Output", "ms"], summary_rows)
    log("DONE", "E2E test pipeline selesai")


if __name__ == "__main__":
    main()
