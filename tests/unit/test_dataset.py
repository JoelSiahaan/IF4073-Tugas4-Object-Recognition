from __future__ import annotations

from pathlib import Path

from objrec.common.dataset import load_dataset_info, load_split, yolo_to_xyxy
from objrec.common.output import log, print_table


def main() -> None:
    data_root = Path("data")
    log("START", "Unit test common/dataset.py")

    rps_info = load_dataset_info("rps", data_root)
    cards_info = load_dataset_info("cards", data_root)
    assert rps_info.class_names == ["paper", "rock", "scissors"]
    assert len(cards_info.class_names) == 52
    assert cards_info.class_names[0] == "10C" and cards_info.class_names[-1] == "QS"
    log("CHECKPOINT 1", "Pemetaan kelas data.yaml valid untuk rps (3) dan cards (52)")

    expected = [
        ("rps", "train", 483),
        ("rps", "valid", 138),
        ("rps", "test", 69),
        ("cards", "train", 3640),
        ("cards", "valid", 1040),
        ("cards", "test", 520),
    ]
    rows: list[list[object]] = []
    for problem, split, count in expected:
        samples = load_split(problem, split, data_root)
        assert len(samples) == count, f"{problem}/{split}: {len(samples)} != {count}"
        assert samples[0].image_path.exists(), f"Citra tidak ditemukan: {samples[0].image_path}"
        rows.append([problem, split, len(samples)])

    print_table("Unit Test Dataset", ["Problem", "Split", "Samples"], rows)

    assert yolo_to_xyxy((0.5, 0.5, 0.2, 0.4), 100, 200) == (40, 60, 60, 140)
    assert yolo_to_xyxy((0.0, 0.0, 0.5, 0.5), 100, 100) == (0, 0, 25, 25)
    assert yolo_to_xyxy((1.0, 1.0, 0.5, 0.5), 100, 100) == (75, 75, 100, 100)
    log("DONE", "Unit test common/dataset.py lulus")


if __name__ == "__main__":
    main()
