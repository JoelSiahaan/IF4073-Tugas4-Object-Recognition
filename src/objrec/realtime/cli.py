from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2

from objrec.common.output import log
from objrec.realtime.detector import RealtimeDetector


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", choices=["rps", "cards"], default="rps")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model-dir", type=Path, default=Path("models/yolo"))
    parser.add_argument("--capture-dir", type=Path, default=Path("doc/figures/realtime"))
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    log("START", f"Membuka webcam index={args.camera} mode={args.problem} (r=rps, c=cards, s=simpan, q=keluar)")
    detector = RealtimeDetector(problem=args.problem, model_dir=args.model_dir, device=args.device)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        log("FATAL", f"Kamera index {args.camera} tidak dapat dibuka")
        raise SystemExit(1)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                log("ERROR", "Gagal membaca frame dari kamera")
                break

            annotated, _, _ = detector.process_frame(frame)
            cv2.imshow("ObjRec Real-Time (YOLO)", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                detector.set_problem("rps")
                log("CHECKPOINT 1", "Beralih ke mode rps")
            elif key == ord("c"):
                detector.set_problem("cards")
                log("CHECKPOINT 2", "Beralih ke mode cards")
            elif key == ord("s"):
                args.capture_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                out = args.capture_dir / f"{detector.problem}_{stamp}.png"
                cv2.imwrite(str(out), annotated)
                log("DONE", f"Tangkapan layar disimpan ke {out}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
