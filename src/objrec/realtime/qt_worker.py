from __future__ import annotations

import threading
from pathlib import Path

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from objrec.common.types import Problem
from objrec.realtime.detector import RealtimeDetector


class CameraWorker(QThread):
    frame_ready = Signal(QImage, float, int)
    error_occurred = Signal(str)

    def __init__(
        self,
        problem: Problem = "rps",
        camera_index: int = 0,
        model_dir: Path = Path("models/yolo"),
        device: str | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._problem: Problem = problem
        self._pending_problem: Problem | None = None
        self._camera_index = camera_index
        self._model_dir = Path(model_dir)
        self._device = device
        self._running = False
        self._lock = threading.Lock()

    def set_problem(self, problem: Problem) -> None:
        with self._lock:
            self._pending_problem = problem

    def stop(self) -> None:
        self._running = False
        self.wait(3000)

    def run(self) -> None:
        try:
            detector = RealtimeDetector(
                problem=self._problem,
                model_dir=self._model_dir,
                device=self._device,
            )
        except Exception as exc:
            self.error_occurred.emit(f"Gagal memuat model YOLO: {exc}")
            return

        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            self.error_occurred.emit(f"Kamera index {self._camera_index} tidak dapat dibuka")
            return

        self._running = True
        try:
            while self._running:
                with self._lock:
                    next_problem = self._pending_problem
                    self._pending_problem = None
                if next_problem is not None and next_problem != detector.problem:
                    detector.set_problem(next_problem)

                ok, frame_bgr = cap.read()
                if not ok:
                    self.error_occurred.emit("Gagal membaca frame dari kamera")
                    break

                annotated_bgr, boxes, fps = detector.process_frame(frame_bgr)
                rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
                self.frame_ready.emit(qimg, fps, len(boxes))
        finally:
            cap.release()
