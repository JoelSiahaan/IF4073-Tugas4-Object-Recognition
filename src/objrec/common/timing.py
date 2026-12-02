"""Pengukuran waktu proses: preprocessing + inferensi, tanpa pemuatan model."""

from __future__ import annotations

import time

import numpy as np

from objrec.common.types import RecognitionResult, Recognizer


def timed_predict(recognizer: Recognizer, image_bgr: np.ndarray) -> RecognitionResult:
    start = time.perf_counter()
    result = recognizer.predict(image_bgr)
    result.elapsed_ms = (time.perf_counter() - start) * 1000.0
    return result
