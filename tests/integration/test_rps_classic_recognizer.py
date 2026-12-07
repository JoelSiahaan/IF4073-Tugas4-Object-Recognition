from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from objrec.classic.rps import RpsClassicRecognizer
from objrec.common.dataset import load_dataset_info, load_split
from objrec.common.output import log, print_table
from objrec.common.timing import timed_predict


def main() -> None:
    model_dir = Path("models/rps_classic")
    data_root = Path("data")
    log("START", "Integration test RpsClassicRecognizer")

    if not (model_dir / "pipeline.joblib").exists():
        log("SKIP", f"Artefak belum ada: {model_dir / 'pipeline.joblib'}")
        return

    info = load_dataset_info("rps", data_root)
    valid_classes = set(info.class_names)
    rec = RpsClassicRecognizer(model_dir=model_dir)
    assert rec.problem == "rps" and rec.method == "classic"

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    blank_res = timed_predict(rec, blank)
    assert blank_res.label is None and blank_res.confidence is None
    expected_keys = (
        {"candidate_windows"}
        if rec.pipeline_name == "hog_detector_hog_svm"
        else {"skin_mask", "face_removed_mask"}
    )
    assert expected_keys.issubset(blank_res.intermediates)
    log("CHECKPOINT 1", f"Citra kosong menghasilkan label=None sesuai kontrak ({rec.pipeline_name})")

    samples = load_split("rps", "valid", data_root)[:5]
    rows: list[list[object]] = []
    for sample in samples:
        img = cv2.imread(str(sample.image_path))
        assert img is not None
        res = timed_predict(rec, img)
        assert res.elapsed_ms > 0
        assert res.label is None or res.label in valid_classes
        assert expected_keys.issubset(res.intermediates)
        conf_str = f"{res.confidence:.3f}" if res.confidence is not None else "-"
        rows.append([sample.image_path.name, sample.label, res.label or "None", conf_str, f"{res.elapsed_ms:.1f}"])

    print_table("Integration Test RpsClassicRecognizer (valid)", ["Image", "True", "Pred", "Conf", "ms"], rows)
    log("DONE", "Integration test RpsClassicRecognizer lulus")


if __name__ == "__main__":
    main()
