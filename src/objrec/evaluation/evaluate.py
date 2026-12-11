from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from objrec.common.dataset import Sample, Split, load_dataset_info, load_split
from objrec.common.output import log, print_table
from objrec.common.registry import get_recognizer
from objrec.common.timing import timed_predict
from objrec.common.types import Method, Problem, RecognitionResult, Recognizer
from objrec.evaluation.metrics import compute_metrics
from objrec.evaluation.plots import annotate_result, plot_confusion_matrix

PROBLEMS: tuple[Problem, ...] = ("rps", "cards")
METHODS: tuple[Method, ...] = ("classic", "yolo")
SAMPLE_CATEGORIES: tuple[str, ...] = ("benar", "salah", "gagal")


def _device_name(recognizer: Recognizer) -> str:
    device = str(getattr(recognizer, "device", "cpu"))
    if device != "cpu":
        import torch

        return f"cuda:{device} ({torch.cuda.get_device_name(int(device))})"
    return f"cpu ({platform.processor() or platform.machine()})"


def _steps_strip(intermediates: dict[str, np.ndarray], height: int = 240) -> np.ndarray | None:
    tiles: list[np.ndarray] = []
    for img in intermediates.values():
        if img is None or img.size == 0:
            continue
        tile = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        width = max(1, int(round(tile.shape[1] * height / tile.shape[0])))
        tiles.append(cv2.resize(tile, (width, height), interpolation=cv2.INTER_AREA))
        tiles.append(np.full((height, 6, 3), 255, dtype=np.uint8))
    return np.hstack(tiles[:-1]) if tiles else None


def _save_samples(
    recognizer: Recognizer,
    samples: list[Sample],
    rows: list[dict[str, Any]],
    out_dir: Path,
    n_per_category: int,
) -> dict[str, int]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_category: dict[str, list[int]] = {cat: [] for cat in SAMPLE_CATEGORIES}
    for idx, row in enumerate(rows):
        if row["pred_label"] == "":
            by_category["gagal"].append(idx)
        elif row["pred_label"] == row["true_label"]:
            by_category["benar"].append(idx)
        else:
            by_category["salah"].append(idx)

    rng = random.Random(4073)
    counts: dict[str, int] = {}
    for cat, indices in by_category.items():
        chosen = sorted(rng.sample(indices, min(n_per_category, len(indices))))
        counts[cat] = len(indices)
        for idx in chosen:
            sample = samples[idx]
            img = cv2.imread(str(sample.image_path))
            result: RecognitionResult = recognizer.predict(img)
            stem = f"{cat}_{sample.image_path.stem}"
            cv2.imwrite(str(out_dir / f"{stem}.jpg"), annotate_result(img, result, sample.label))
            strip = _steps_strip(result.intermediates)
            if strip is not None:
                cv2.imwrite(str(out_dir / f"{stem}_tahapan.jpg"), strip)
    return counts


def _split_root(results_root: Path, split: Split) -> Path:
    return results_root if split == "test" else results_root / split


def evaluate(
    problem: Problem,
    method: Method,
    split: Split,
    data_root: Path,
    models_root: Path,
    results_root: Path,
    device: str | None,
    n_samples: int,
) -> dict[str, Any]:
    info = load_dataset_info(problem, data_root)
    samples = load_split(problem, split, data_root)
    base_dir = _split_root(results_root, split)
    out_dir = base_dir / f"{problem}_{method}"
    out_dir.mkdir(parents=True, exist_ok=True)

    log("LOAD", f"Memuat recognizer {problem}/{method}")
    recognizer = get_recognizer(problem, method, models_root=models_root, device=device)

    warmup = cv2.imread(str(samples[0].image_path))
    recognizer.predict(warmup)

    rows: list[dict[str, Any]] = []
    for i, sample in enumerate(samples, start=1):
        img = cv2.imread(str(sample.image_path))
        if img is None:
            raise RuntimeError(f"Gagal membaca citra: {sample.image_path}")
        result = timed_predict(recognizer, img)
        rows.append({
            "image": sample.image_path.name,
            "true_label": sample.label,
            "pred_label": result.label or "",
            "confidence": f"{result.confidence:.4f}" if result.confidence is not None else "",
            "elapsed_ms": f"{result.elapsed_ms:.2f}",
        })
        if i % 100 == 0 or i == len(samples):
            log("EVAL", f"{problem}/{method}: {i}/{len(samples)} citra")

    with (out_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metrics, cm = compute_metrics(
        [r["true_label"] for r in rows],
        [r["pred_label"] or None for r in rows],
        info.class_names,
        [float(r["elapsed_ms"]) for r in rows],
    )
    metrics = {"problem": problem, "method": method, "split": split, **metrics, "device": _device_name(recognizer)}

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    title_problem = "Rock-Paper-Scissors" if problem == "rps" else "Kartu Remi"
    title_method = "Klasik" if method == "classic" else "YOLO"
    plot_confusion_matrix(
        cm,
        info.class_names,
        f"Confusion Matrix {title_problem} - {title_method} ({split}, Acc={metrics['accuracy']:.4f})",
        out_dir / "confusion.png",
    )

    if n_samples > 0:
        counts = _save_samples(recognizer, samples, rows, base_dir / "samples" / f"{problem}_{method}", n_samples)
        log("SAMPLES", f"{problem}/{method}: benar={counts['benar']}, salah={counts['salah']}, gagal={counts['gagal']}")

    log(
        "DONE",
        f"{problem}/{method}: Acc={metrics['accuracy']:.4f}, F1={metrics['macro_f1']:.4f}, "
        f"{metrics['mean_ms']:.1f} ms/citra -> {out_dir}",
    )
    return metrics


def _write_summary(results_root: Path, split: Split) -> None:
    base_dir = _split_root(results_root, split)
    rows: list[dict[str, Any]] = []
    for problem in PROBLEMS:
        for method in METHODS:
            path = base_dir / f"{problem}_{method}" / "metrics.json"
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as f:
                m = json.load(f)
            if m.get("split") != split:
                continue
            rows.append(m)
    if not rows:
        return

    fields = ["problem", "method", "split", "n_images", "n_correct", "n_not_detected", "accuracy", "macro_f1", "mean_ms", "std_ms", "median_ms", "device"]
    with (base_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: r.get(k, "") for k in fields} for r in rows])

    print_table(
        f"Perbandingan Metode Klasik vs YOLO ({split})",
        ["Problem", "Method", "Images", "Not Detected", "Accuracy", "Macro F1", "Mean ms"],
        [
            [r["problem"], r["method"], r["n_images"], r["n_not_detected"], f"{r['accuracy']:.4f}", f"{r['macro_f1']:.4f}", f"{r['mean_ms']:.1f}"]
            for r in rows
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", choices=("rps", "cards", "all"), default="all")
    parser.add_argument("--method", choices=("classic", "yolo", "all"), default="all")
    parser.add_argument("--split", choices=("train", "valid", "test"), default="test")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--models-root", type=Path, default=Path("models"))
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cpu", help="Perangkat YOLO; default cpu agar sama dengan metode klasik")
    parser.add_argument("--samples", type=int, default=4, help="Jumlah contoh per kategori (benar/salah/gagal)")
    args = parser.parse_args()

    problems = PROBLEMS if args.problem == "all" else (args.problem,)
    methods = METHODS if args.method == "all" else (args.method,)

    log("START", f"Evaluasi split={args.split}, problem={args.problem}, method={args.method}, device YOLO={args.device}")
    for problem in problems:
        for method in methods:
            evaluate(
                problem,
                method,
                args.split,
                args.data_root,
                args.models_root,
                args.results_root,
                args.device,
                args.samples,
            )
    _write_summary(args.results_root, args.split)


if __name__ == "__main__":
    main()
