from __future__ import annotations

from pathlib import Path

import cv2

from objrec.common.dataset import load_dataset_info, load_split
from objrec.common.output import log, print_table
from objrec.common.timing import timed_predict
from objrec.common.types import Problem
from objrec.yolo import YoloRecognizer


def _check_problem(problem: Problem, model_dir: Path, data_root: Path) -> list[list[object]]:
    weights = model_dir / f"{problem}_best.pt"
    if not weights.exists():
        log("SKIP", f"YoloRecognizer({problem}) dilewati: {weights} belum ada")
        return []

    info = load_dataset_info(problem, data_root)
    valid_classes = set(info.class_names)
    rec = YoloRecognizer(problem=problem, model_dir=model_dir)
    assert rec.problem == problem and rec.method == "yolo"

    samples = load_split(problem, "valid", data_root)[:3]
    rows: list[list[object]] = []
    for sample in samples:
        img = cv2.imread(str(sample.image_path))
        assert img is not None
        res = timed_predict(rec, img)
        assert res.elapsed_ms > 0
        if res.boxes:
            top = max(res.boxes, key=lambda b: b.confidence)
            assert res.label == top.label and res.confidence == top.confidence
            assert res.label in valid_classes
        else:
            assert res.label is None and res.confidence is None
        conf_str = f"{res.confidence:.3f}" if res.confidence is not None else "-"
        rows.append([problem, sample.image_path.name, sample.label, res.label or "None", conf_str, len(res.boxes), f"{res.elapsed_ms:.1f}"])
    return rows


def main() -> None:
    model_dir = Path("models/yolo")
    data_root = Path("data")
    log("START", "Integration test YoloRecognizer (rps & cards)")

    rows: list[list[object]] = []
    rows.extend(_check_problem("rps", model_dir, data_root))
    log("CHECKPOINT 1", "Pengecekan YoloRecognizer(rps) selesai")
    rows.extend(_check_problem("cards", model_dir, data_root))
    log("CHECKPOINT 2", "Pengecekan YoloRecognizer(cards) selesai")

    if rows:
        print_table("Integration Test YoloRecognizer (valid)", ["Problem", "Image", "True", "Pred", "Conf", "Boxes", "ms"], rows)
    log("DONE", "Integration test YoloRecognizer selesai")


if __name__ == "__main__":
    main()
