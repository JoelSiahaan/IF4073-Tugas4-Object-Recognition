from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO

from objrec.common.types import Box, Method, Problem, RecognitionResult

DEFAULT_YOLO_PARAMS: dict[str, Any] = {
    "conf_threshold": 0.25,
    "iou_threshold": 0.45,
    "imgsz": 640,
}


class YoloRecognizer:
    method: Method = "yolo"

    def __init__(
        self,
        problem: Problem,
        model_dir: Path = Path("models/yolo"),
        device: str | None = None,
    ) -> None:
        self.problem: Problem = problem
        self.model_dir = Path(model_dir)
        self.device = device or ("0" if torch.cuda.is_available() else "cpu")

        cfg_path = self.model_dir / "config.json"
        if cfg_path.exists():
            with cfg_path.open("r", encoding="utf-8") as f:
                full_cfg = json.load(f)
            params = {**DEFAULT_YOLO_PARAMS, **full_cfg.get(problem, {})}
        else:
            params = dict(DEFAULT_YOLO_PARAMS)

        self.conf_threshold = float(params["conf_threshold"])
        self.iou_threshold = float(params["iou_threshold"])
        self.imgsz = int(params["imgsz"])

        weights_path = self.model_dir / f"{problem}_best.pt"
        self.model = YOLO(str(weights_path))
        self.names: dict[int, str] = dict(self.model.names)

        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.model.predict(
            dummy,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

    def predict(self, image_bgr: np.ndarray) -> RecognitionResult:
        preds = self.model.predict(
            image_bgr,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        boxes: list[Box] = []
        if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
            raw = preds[0].boxes
            xyxy_arr = raw.xyxy.cpu().numpy()
            conf_arr = raw.conf.cpu().numpy()
            cls_arr = raw.cls.cpu().numpy().astype(int)
            for coords, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                x1, y1, x2, y2 = (int(round(v)) for v in coords)
                boxes.append(
                    Box(
                        label=self.names[int(cls_id)],
                        confidence=float(conf),
                        xyxy=(x1, y1, x2, y2),
                    )
                )

        if not boxes:
            return RecognitionResult(label=None, confidence=None, boxes=[])

        top = max(boxes, key=lambda b: b.confidence)
        return RecognitionResult(label=top.label, confidence=top.confidence, boxes=boxes)
