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


def train(config_path: str = "training/configs/detector.yaml") -> None:
    """Fine-tune YOLO11 on squash player dataset."""
    config = yaml.safe_load(Path(config_path).read_text())

    model = YOLO(config["model"])

    model.train(
        data=config["data"],
        epochs=config["epochs"],
        imgsz=config["imgsz"],
        batch=config["batch"],
        patience=config["patience"],
        optimizer=config["optimizer"],
        lr0=config["lr0"],
        lrf=config["lrf"],
        weight_decay=config["weight_decay"],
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
        project=config["project"],
        name=config["name"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="training/configs/detector.yaml")
    args = parser.parse_args()
    train(args.config)
