"""Export trained models to ONNX/CoreML for optimized inference.

Usage:
    python training/scripts/export_models.py
"""

from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO


def export_detector(
    model_path: str = "data/models/detector/squash_player_v1/weights/best.pt",
    formats: list[str] | None = None,
) -> None:
    """Export YOLO detector to optimized formats."""
    if formats is None:
        formats = ["onnx", "coreml"]

    if not Path(model_path).exists():
        print(f"Model not found at {model_path}")
        return

    model = YOLO(model_path)

    for fmt in formats:
        print(f"Exporting to {fmt}...")
        model.export(format=fmt)
        print(f"  Done: {fmt}")


if __name__ == "__main__":
    export_detector()
