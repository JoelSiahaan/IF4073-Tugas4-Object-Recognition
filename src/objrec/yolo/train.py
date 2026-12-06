from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

from objrec.common.dataset import load_dataset_info
from objrec.common.output import log, print_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", choices=["rps", "cards"], required=True)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    info = load_dataset_info(args.problem, args.data_root)
    fliplr = 0.0 if args.problem == "cards" else 0.5
    run_name = args.name or f"{args.problem}_{Path(args.model).stem}"

    log("START", f"Fine-tuning YOLO {args.model} untuk {args.problem} di device={args.device}")
    model = YOLO(args.model)
    results = model.train(
        data=str(info.yaml_path.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        fliplr=fliplr,
        seed=4073,
        name=run_name,
    )

    save_dir = Path(results.save_dir)
    print_table(
        "Ringkasan Training YOLO",
        ["Field", "Value"],
        [
            ["Problem", args.problem],
            ["Base Model", args.model],
            ["Device", args.device],
            ["fliplr", fliplr],
            ["Save Dir", save_dir],
            ["Best Weights", save_dir / "weights" / "best.pt"],
        ],
    )
    log("DONE", f"Training YOLO selesai: {save_dir}")


if __name__ == "__main__":
    main()
