from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from objrec.classic.cards.features import extract_corner, extract_corner_template, extract_features, match_templates
from objrec.classic.cards.preprocessing import extract_card
from objrec.common.types import Method, Problem, RecognitionResult


class CardsClassicRecognizer:
    problem: Problem = "cards"
    method: Method = "classic"

    def __init__(self, model_dir: Path = Path("models/cards_classic")) -> None:
        self.model_dir = Path(model_dir)
        with (self.model_dir / "config.json").open("r", encoding="utf-8") as f:
            self.config = json.load(f)
        self.pipeline_name: str = str(self.config.get("pipeline", "card_warp_hog_svm"))
        self.class_names: list[str] = list(self.config["class_names"])

        if self.pipeline_name == "card_warp_corner_template":
            self.templates: np.ndarray | None = np.load(self.model_dir / "templates.npy")
            self.pipeline = None
        else:
            self.templates = None
            self.pipeline = joblib.load(self.model_dir / "pipeline.joblib")

    def predict(self, image_bgr: np.ndarray) -> RecognitionResult:
        warped, intermediates = extract_card(image_bgr, self.config.get("preprocessing"))
        if warped is None:
            return RecognitionResult(label=None, confidence=None, intermediates=intermediates)

        feat_cfg = self.config.get("features")
        intermediates["corner"] = extract_corner(warped, feat_cfg).copy()

        if self.pipeline_name == "card_warp_corner_template":
            assert self.templates is not None
            scores = match_templates(extract_corner_template(warped, feat_cfg), self.templates)
            pred_idx = int(np.argmax(scores))
            return RecognitionResult(
                label=self.class_names[pred_idx],
                confidence=float(scores[pred_idx]),
                intermediates=intermediates,
            )

        assert self.pipeline is not None
        feat, hog_vis = extract_features(warped, feat_cfg, visualize=True)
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
