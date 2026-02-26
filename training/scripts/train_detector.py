"""Fine-tune YOLO11 for squash player detection.

Usage:
    python training/scripts/train_detector.py
    python training/scripts/train_detector.py --config training/configs/detector.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def train(config_path: str = "training/configs/detector.yaml") -> Path:
    """Fine-tune YOLO11 on squash player dataset.

    Returns:
        Path to the best model weights.
    """
    config = yaml.safe_load(Path(config_path).read_text())

    model = YOLO(config["model"])

    results = model.train(
        data=config["data"],
        epochs=config["epochs"],
        imgsz=config["imgsz"],
        batch=config["batch"],
        patience=config["patience"],
        optimizer=config["optimizer"],
        lr0=config["lr0"],
        lrf=config["lrf"],
        weight_decay=config["weight_decay"],
        warmup_epochs=config.get("warmup_epochs", 3),
        hsv_h=config["hsv_h"],
        hsv_s=config["hsv_s"],
        hsv_v=config["hsv_v"],
        degrees=config["degrees"],
        translate=config["translate"],
        scale=config["scale"],
        flipud=config["flipud"],
        fliplr=config["fliplr"],
        mosaic=config["mosaic"],
        device=config.get("device"),
        workers=config.get("workers", 8),
        project=config["project"],
        name=config["name"],
    )

    # Log validation metrics
    if results and hasattr(results, "results_dict"):
        metrics = results.results_dict
        print("\n--- Validation Metrics ---")
        for key in ["metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)",
                     "metrics/mAP50-95(B)"]:
            if key in metrics:
                print(f"  {key}: {metrics[key]:.4f}")

    # Find best weights
    save_dir = Path(config["project"]) / config["name"]
    best_weights = save_dir / "weights" / "best.pt"
    if best_weights.exists():
        print(f"\nBest weights: {best_weights}")
    else:
        # Ultralytics may append a number to the name if it already exists
        for candidate in save_dir.parent.glob(f"{config['name']}*/weights/best.pt"):
            best_weights = candidate
            print(f"\nBest weights: {best_weights}")
            break

    return best_weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11 for squash player detection")
    parser.add_argument("--config", default="training/configs/detector.yaml")
    args = parser.parse_args()
    train(args.config)
