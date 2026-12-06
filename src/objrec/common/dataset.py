from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from objrec.common.types import Problem

Split = Literal["train", "valid", "test"]

PROBLEM_DIRS: dict[Problem, str] = {
    "rps": "rock-paper-scissors",
    "cards": "playing-cards",
}


@dataclass(frozen=True)
class DatasetInfo:
    root: Path
    yaml_path: Path
    class_names: list[str]


@dataclass(frozen=True)
class Sample:
    image_path: Path
    label_path: Path
    class_id: int
    label: str
    bbox_xywh_norm: tuple[float, float, float, float]


def load_dataset_info(problem: Problem, data_root: Path = Path("data")) -> DatasetInfo:
    root = data_root / PROBLEM_DIRS[problem]
    yaml_path = root / "data.yaml"
    with yaml_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    class_names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    return DatasetInfo(root=root, yaml_path=yaml_path, class_names=class_names)


def load_split(problem: Problem, split: Split, data_root: Path = Path("data")) -> list[Sample]:
    info = load_dataset_info(problem, data_root)
    split_dir = info.root / split
    csv_path = split_dir / "annotations.csv"
    samples: list[Sample] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            filename = row["filename"]
            class_id = int(row["class_id"])
            bbox = (
                float(row["x_center"]),
                float(row["y_center"]),
                float(row["width_norm"]),
                float(row["height_norm"]),
            )
            samples.append(
                Sample(
                    image_path=split_dir / "images" / filename,
                    label_path=split_dir / "labels" / f"{Path(filename).stem}.txt",
                    class_id=class_id,
                    label=info.class_names[class_id],
                    bbox_xywh_norm=bbox,
                )
            )
    return samples


def yolo_to_xyxy(
    bbox_xywh_norm: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    xc, yc, bw, bh = bbox_xywh_norm
    x1 = max(0, int(round((xc - bw / 2.0) * width)))
    y1 = max(0, int(round((yc - bh / 2.0) * height)))
    x2 = min(width, int(round((xc + bw / 2.0) * width)))
    y2 = min(height, int(round((yc + bh / 2.0) * height)))
    return (x1, y1, x2, y2)
