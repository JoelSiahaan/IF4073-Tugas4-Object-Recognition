from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from objrec.common.types import Box, Problem
from objrec.yolo.recognizer import YoloRecognizer


class RealtimeDetector:
    def __init__(
        self,
        problem: Problem = "rps",
        model_dir: Path = Path("models/yolo"),
        device: str | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = device
        self._recognizers: dict[Problem, YoloRecognizer] = {}
        self.problem: Problem = problem
        self._fps: float = 0.0
        self._last_ts: float | None = None
        self._get_recognizer(problem)

    def _get_recognizer(self, problem: Problem) -> YoloRecognizer:
        if problem not in self._recognizers:
            self._recognizers[problem] = YoloRecognizer(
                problem=problem,
                model_dir=self.model_dir,
                device=self.device,
            )
        return self._recognizers[problem]

    def set_problem(self, problem: Problem) -> None:
        self._get_recognizer(problem)
        self.problem = problem

    def process_frame(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, list[Box], float]:
        now = time.perf_counter()
        if self._last_ts is not None:
            dt = now - self._last_ts
            if dt > 0:
                inst_fps = 1.0 / dt
                self._fps = inst_fps if self._fps == 0.0 else 0.9 * self._fps + 0.1 * inst_fps
        self._last_ts = now

        recognizer = self._get_recognizer(self.problem)
        result = recognizer.predict(frame_bgr)
        annotated = frame_bgr.copy()

        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)
            text = f"{box.label} {box.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            top_y = max(y1 - th - 6, 0)
            cv2.rectangle(annotated, (x1, top_y), (x1 + tw + 6, top_y + th + 6), (0, 200, 0), -1)
            cv2.putText(
                annotated,
                text,
                (x1 + 3, top_y + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )

        hud = f"Mode: {self.problem} | FPS: {self._fps:.1f} | Det: {len(result.boxes)}"
        cv2.putText(annotated, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        return annotated, result.boxes, self._fps
