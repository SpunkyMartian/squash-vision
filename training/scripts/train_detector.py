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

    # Resolve dataset YAML path relative to repo root (works on any machine)
    repo_root = Path(__file__).resolve().parent.parent.parent
    data_yaml = Path(config["data"])
    if not data_yaml.is_absolute():
        data_yaml = repo_root / data_yaml

    # Rewrite the dataset YAML 'path' field to an absolute path for ultralytics
    dataset_config = yaml.safe_load(data_yaml.read_text())
    dataset_path = Path(dataset_config["path"])
    if not dataset_path.is_absolute():
        dataset_path = (data_yaml.parent / dataset_path).resolve()
        dataset_config["path"] = str(dataset_path)
        # Write a temporary resolved copy next to the original
        resolved_yaml = data_yaml.parent / f".{data_yaml.stem}_resolved.yaml"
        resolved_yaml.write_text(yaml.dump(dataset_config))
        data_path = str(resolved_yaml)
    else:
        data_path = str(data_yaml)

    model = YOLO(config["model"])

    results = model.train(
        data=data_path,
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
        close_mosaic=config.get("close_mosaic", 10),
        device=config.get("device"),
        workers=config.get("workers", 8),
        project=config["project"],
        name=config["name"],
    )

    # Log validation metrics
    if results and hasattr(results, "results_dict"):
        metrics = results.results_dict
        print("\n--- Validation Metrics ---")
        for key in [
            "metrics/precision(B)",
            "metrics/recall(B)",
            "metrics/mAP50(B)",
            "metrics/mAP50-95(B)",
        ]:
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
