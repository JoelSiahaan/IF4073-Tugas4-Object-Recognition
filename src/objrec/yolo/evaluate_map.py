from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import torch
from sklearn.metrics import accuracy_score, f1_score
from ultralytics import YOLO

from objrec.common.dataset import load_dataset_info, load_split
from objrec.common.output import log, print_table
from objrec.common.types import Problem


def _tune_valid(
    problem: Problem,
    weights_path: Path,
    data_root: Path,
    imgsz: int,
    device: str,
) -> dict[str, Any]:
    info = load_dataset_info(problem, data_root)
    samples = load_split(problem, "valid", data_root)
    model = YOLO(str(weights_path))
    names: dict[int, str] = dict(model.names)

    images = [cv2.imread(str(s.image_path)) for s in samples]
    y_true = [s.label for s in samples]

    confs = [0.15, 0.25, 0.35, 0.45, 0.55]
    ious = [0.45, 0.60]
    rows: list[list[object]] = []
    best_key = (-1.0, -1.0)
    best_cfg: dict[str, Any] = {"conf_threshold": 0.25, "iou_threshold": 0.45, "imgsz": imgsz}

    for iou in ious:
        for conf in confs:
            y_pred: list[str] = []
            failed = 0
            for img in images:
                preds = model.predict(img, conf=conf, iou=iou, imgsz=imgsz, device=device, verbose=False)
                if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
                    raw = preds[0].boxes
                    best_i = int(raw.conf.argmax().item())
                    cls_id = int(raw.cls[best_i].item())
                    y_pred.append(names[cls_id])
                else:
                    y_pred.append("__NONE__")
                    failed += 1
            acc = float(accuracy_score(y_true, y_pred))
            macro_f1 = float(f1_score(y_true, y_pred, labels=info.class_names, average="macro", zero_division=0))
            rows.append([f"{conf:.2f}", f"{iou:.2f}", f"{acc:.4f}", f"{macro_f1:.4f}", failed])
            if (macro_f1, acc) > best_key:
                best_key = (macro_f1, acc)
                best_cfg = {
                    "conf_threshold": conf,
                    "iou_threshold": iou,
                    "imgsz": imgsz,
                    "valid_accuracy": round(acc, 4),
                    "valid_macro_f1": round(macro_f1, 4),
                }

    print_table(f"Tuning Threshold YOLO {problem} (valid)", ["Conf", "IoU", "Accuracy", "Macro F1", "Failed"], rows)
    return best_cfg


def _eval_test_map(
    problem: Problem,
    weights_path: Path,
    data_root: Path,
    imgsz: int,
    iou: float,
    device: str,
) -> dict[str, float]:
    info = load_dataset_info(problem, data_root)
    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(info.yaml_path.resolve()),
        split="test",
        imgsz=imgsz,
        iou=iou,
        device=device,
        verbose=False,
    )
    return {
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["tune-valid", "eval-test"], required=True)
    parser.add_argument("--problems", nargs="+", choices=["rps", "cards"], default=["rps", "cards"])
    parser.add_argument("--model-dir", type=Path, default=Path("models/yolo"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/yolo"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg_path = args.model_dir / "config.json"
    full_cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    if args.mode == "tune-valid":
        log("START", "Memulai tuning threshold YOLO pada split valid")
        for idx, problem in enumerate(args.problems, start=1):
            weights = args.model_dir / f"{problem}_best.pt"
            full_cfg[problem] = _tune_valid(problem, weights, args.data_root, args.imgsz, args.device)
            log(f"CHECKPOINT {idx}", f"Tuning {problem} selesai")
        args.model_dir.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(full_cfg, indent=2), encoding="utf-8")
        log("DONE", f"Konfigurasi threshold disimpan ke {cfg_path}")
        return

    log("START", "Memulai evaluasi mAP50 dan mAP50-95 YOLO pada test set")
    summary: dict[str, dict[str, float]] = {}
    rows: list[list[object]] = []
    for idx, problem in enumerate(args.problems, start=1):
        weights = args.model_dir / f"{problem}_best.pt"
        iou = float(full_cfg.get(problem, {}).get("iou_threshold", 0.45))
        imgsz = int(full_cfg.get(problem, {}).get("imgsz", args.imgsz))
        res = _eval_test_map(problem, weights, args.data_root, imgsz, iou, args.device)
        summary[problem] = res
        rows.append([problem, f"{res['mAP50']:.4f}", f"{res['mAP50_95']:.4f}", f"{res['precision']:.4f}", f"{res['recall']:.4f}"])
        log(f"CHECKPOINT {idx}", f"Evaluasi test mAP {problem} selesai")

    print_table("Hasil Evaluasi Deteksi YOLO (test)", ["Problem", "mAP50", "mAP50-95", "Precision", "Recall"], rows)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.results_dir / "test_map_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("DONE", f"Ringkasan mAP disimpan ke {out_path}")


if __name__ == "__main__":
    main()
