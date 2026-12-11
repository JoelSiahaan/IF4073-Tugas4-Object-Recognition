from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from objrec.common.registry import get_recognizer
from objrec.common.timing import timed_predict
from objrec.common.types import Method, Problem, Recognizer

PROBLEM_TITLES: dict[str, str] = {"rps": "rock-paper-scissors", "cards": "playing cards"}
METHOD_TITLES: dict[str, str] = {"classic": "classical", "yolo": "YOLO"}


class RecognitionWorker(QObject):
    finished = Signal(object, str, str)
    failed = Signal(str)
    status = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._cache: dict[tuple[str, str], Recognizer] = {}

    @Slot(str, str, object)
    def run(self, problem: Problem, method: Method, image_bgr: np.ndarray) -> None:
        try:
            key = (problem, method)
            if key not in self._cache:
                self.status.emit(f"Loading {METHOD_TITLES[method]} model for {PROBLEM_TITLES[problem]}...")
                recognizer = get_recognizer(problem, method)
                recognizer.predict(image_bgr)
                self._cache[key] = recognizer
            self.status.emit("Processing image...")
            result = timed_predict(self._cache[key], image_bgr)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.finished.emit(result, problem, method)
