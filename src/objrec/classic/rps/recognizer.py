from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from objrec.classic.rps.features import extract_features
from objrec.classic.rps.preprocessing import extract_hand_roi, load_face_cascade
from objrec.common.types import Method, Problem, RecognitionResult


class RpsClassicRecognizer:
    problem: Problem = "rps"
    method: Method = "classic"

    def __init__(self, model_dir: Path = Path("models/rps_classic")) -> None:
        self.model_dir = Path(model_dir)
        with (self.model_dir / "config.json").open("r", encoding="utf-8") as f:
            self.config = json.load(f)
        self.pipeline = joblib.load(self.model_dir / "pipeline.joblib")
        self.face_cascade = load_face_cascade()
        self.class_names: list[str] = list(self.config["class_names"])

    def predict(self, image_bgr: np.ndarray) -> RecognitionResult:
        roi_bgr, roi_mask, intermediates = extract_hand_roi(
            image_bgr,
            self.face_cascade,
            self.config.get("preprocessing"),
        )
        if roi_bgr is None or roi_mask is None:
            return RecognitionResult(label=None, confidence=None, intermediates=intermediates)

        feat, hog_vis = extract_features(
            roi_bgr,
            roi_mask,
            self.config.get("features"),
            visualize=True,
        )
        if hog_vis is not None:
            intermediates["hog_vis"] = hog_vis

        probs = self.pipeline.predict_proba(feat.reshape(1, -1))[0]
        pred_idx = int(np.argmax(probs))
        return RecognitionResult(
            label=self.class_names[pred_idx],
            confidence=float(probs[pred_idx]),
            intermediates=intermediates,
        )
