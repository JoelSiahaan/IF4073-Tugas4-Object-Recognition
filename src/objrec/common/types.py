"""Bentuk hasil yang dipakai bersama oleh semua metode, GUI, dan evaluasi."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

Problem = Literal["rps", "cards"]
Method = Literal["classic", "yolo"]


@dataclass
class Box:
    label: str
    confidence: float
    xyxy: tuple[int, int, int, int]


@dataclass
class RecognitionResult:
    label: str | None
    confidence: float | None = None
    boxes: list[Box] = field(default_factory=list)
    intermediates: dict[str, np.ndarray] = field(default_factory=dict)
    elapsed_ms: float = 0.0


class Recognizer(Protocol):
    problem: Problem
    method: Method

    def predict(self, image_bgr: np.ndarray) -> RecognitionResult: ...
