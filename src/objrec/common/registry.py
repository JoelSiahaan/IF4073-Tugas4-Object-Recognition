from __future__ import annotations

from pathlib import Path

from objrec.common.types import Method, Problem, Recognizer


def get_recognizer(
    problem: Problem,
    method: Method,
    models_root: Path = Path("models"),
    device: str | None = None,
) -> Recognizer:
    if method == "yolo":
        from objrec.yolo.recognizer import YoloRecognizer

        return YoloRecognizer(problem, model_dir=models_root / "yolo", device=device)
    if problem == "rps":
        from objrec.classic.rps.recognizer import RpsClassicRecognizer

        return RpsClassicRecognizer(model_dir=models_root / "rps_classic")
    if problem == "cards":
        from objrec.classic.cards.recognizer import CardsClassicRecognizer

        return CardsClassicRecognizer(model_dir=models_root / "cards_classic")
    raise ValueError(f"Kombinasi tidak dikenal: problem={problem}, method={method}")
