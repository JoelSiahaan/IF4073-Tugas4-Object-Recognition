from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from objrec.classic.rps.detector import detect_hand_roi
from objrec.classic.rps.features import extract_features, extract_hog_features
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
        self.pipeline_name: str = str(self.config.get("pipeline", "skin_violajones_hog_shape_svm"))
        self.class_names: list[str] = list(self.config["class_names"])

        if self.pipeline_name == "hog_detector_hog_svm":
            self.hand_detector = joblib.load(self.model_dir / "hand_detector.joblib")
            self.face_cascade = None
        else:
            self.hand_detector = None
            self.face_cascade = load_face_cascade()

    def predict(self, image_bgr: np.ndarray) -> RecognitionResult:
        if self.pipeline_name == "hog_detector_hog_svm":
            assert self.hand_detector is not None
            roi_bgr, intermediates = detect_hand_roi(
                image_bgr,
                self.hand_detector,
                self.config.get("detector"),
            )
            if roi_bgr is None:
                return RecognitionResult(label=None, confidence=None, intermediates=intermediates)
            feat, hog_vis = extract_hog_features(
                roi_bgr,
                self.config.get("features"),
                visualize=True,
            )
        else:
            assert self.face_cascade is not None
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

        x = feat.reshape(1, -1)
        pred_idx = int(self.pipeline.predict(x)[0])
        probs = self.pipeline.predict_proba(x)[0]
        return RecognitionResult(
            label=self.class_names[pred_idx],
            confidence=float(probs[list(self.pipeline.classes_).index(pred_idx)]),
            intermediates=intermediates,
        )
