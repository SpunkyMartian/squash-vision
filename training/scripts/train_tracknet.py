"""Train TrackNetV3 for squash ball detection.

Usage:
    python training/scripts/train_tracknet.py
    python training/scripts/train_tracknet.py --config training/configs/tracknet.yaml

Requires annotated data in CSV format:
    Frame, Visibility, X, Y
    0, 1, 523.0, 412.0
    1, 1, 530.0, 408.0
    2, 0, 0, 0        # not visible
    ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def train(config_path: str = "training/configs/tracknet.yaml") -> None:
    """Train TrackNetV3 on squash ball dataset."""
    config = yaml.safe_load(Path(config_path).read_text())

    print(f"TrackNet training config loaded from {config_path}")
    print(f"  Input size: {config['input_width']}x{config['input_height']}")
    print(f"  Epochs: {config['epochs']}")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Background subtraction: {config['use_background_subtraction']}")

    # Check for training data
    train_dir = Path(config["train_dir"])
    if not train_dir.exists():
        print(
            f"\nTraining data not found at {train_dir}."
            "\nTo prepare training data:"
            "\n  1. Extract frames: ffmpeg -i video.mp4 -q:v 2 data/frames/%06d.jpg"
            "\n  2. Annotate ball positions using CVAT or RoboFlow"
            "\n  3. Export as CSV with columns: Frame, Visibility, X, Y"
            "\n  4. Place train/val splits in the configured directories"
        )
        return

    # Import model
    import sys

    sys.path.insert(0, "src")
    from ball.tracknet import TrackNet

    model = TrackNet()
    print(f"\nTrackNet model created: {sum(p.numel() for p in model.parameters()):,} parameters")

    # TODO: Implement full training loop with:
    # - Dataset loading from CSV annotations
    # - Gaussian heatmap ground truth generation
    # - Training with BCE loss
    # - Validation with F1-score metric
    # - Background subtraction preprocessing
    # - Checkpoint saving
    print("\nFull training loop will be implemented in Phase 3.")
    print("For now, use the pre-trained model or transfer from tennis/badminton weights.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="training/configs/tracknet.yaml")
    args = parser.parse_args()
    train(args.config)
