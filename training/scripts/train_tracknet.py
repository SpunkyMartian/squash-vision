"""Train TrackNetV2 for squash ball detection.

Usage:
    PYTHONPATH=src python training/scripts/train_tracknet.py
    PYTHONPATH=src python training/scripts/train_tracknet.py --config training/configs/tracknet.yaml

Requires annotated data organized as:
    data/annotations/ball/train/
        match_001/
            video.mp4           (or symlink)
            annotations.csv     (Frame, Visibility, X, Y)
        match_002/
            ...
    data/annotations/ball/val/
        ...

CSV format (coordinates at original video resolution):
    Frame,Visibility,X,Y
    0,1,523.0,412.0     # visible
    1,1,530.0,408.0     # visible
    2,0,0,0             # not visible
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset


class BallDataset(Dataset):
    """Dataset for TrackNet ball detection training.

    Loads 3 consecutive frames + Gaussian heatmap targets from
    video files and CSV annotations.
    """

    def __init__(
        self,
        data_dir: str,
        input_width: int = 512,
        input_height: int = 288,
        n_frames: int = 3,
        sigma: float = 2.5,
        augment: bool = False,
    ):
        self.input_width = input_width
        self.input_height = input_height
        self.n_frames = n_frames
        self.sigma = sigma
        self.augment = augment

        # Discover all annotated sequences
        self.samples: list[tuple[Path, int]] = []  # (match_dir, start_frame)
        data_path = Path(data_dir)
        if not data_path.exists():
            print(f"Warning: data directory {data_path} does not exist")
            return

        for match_dir in sorted(data_path.iterdir()):
            if not match_dir.is_dir():
                continue
            csv_file = match_dir / "annotations.csv"
            video_file = self._find_video(match_dir)
            if not csv_file.exists() or not video_file:
                continue

            # Parse annotations to find valid frame ranges
            annotations = self._load_annotations(csv_file)
            if not annotations:
                continue

            max_frame = max(annotations.keys())
            # Create samples: each is a triplet starting at frame i
            for start in range(0, max_frame - n_frames + 2):
                self.samples.append((match_dir, start))

        print(f"  Loaded {len(self.samples)} samples from {data_path}")

    @staticmethod
    def _find_video(match_dir: Path) -> Path | None:
        for ext in [".mp4", ".avi", ".mkv", ".mov"]:
            for f in match_dir.glob(f"*{ext}"):
                return f
        return None

    @staticmethod
    def _load_annotations(csv_file: Path) -> dict[int, tuple[int, float, float]]:
        """Load CSV: Frame,Visibility,X,Y -> {frame: (vis, x, y)}."""
        annotations = {}
        for line in csv_file.read_text().strip().split("\n")[1:]:  # skip header
            parts = line.strip().split(",")
            if len(parts) >= 4:
                frame = int(parts[0])
                vis = int(parts[1])
                x = float(parts[2])
                y = float(parts[3])
                annotations[frame] = (vis, x, y)
        return annotations

    def _generate_heatmap(
        self, x: float, y: float, visible: bool
    ) -> np.ndarray:
        """Generate Gaussian heatmap target at (x, y) in model resolution."""
        heatmap = np.zeros((self.input_height, self.input_width), dtype=np.float32)
        if not visible or x <= 0 or y <= 0:
            return heatmap

        # Clamp to valid range
        x = min(max(x, 0), self.input_width - 1)
        y = min(max(y, 0), self.input_height - 1)

        # Generate Gaussian
        xx, yy = np.meshgrid(
            np.arange(self.input_width, dtype=np.float32),
            np.arange(self.input_height, dtype=np.float32),
        )
        heatmap = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * self.sigma**2))
        return heatmap

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        match_dir, start_frame = self.samples[idx]
        video_file = self._find_video(match_dir)
        annotations = self._load_annotations(match_dir / "annotations.csv")

        cap = cv2.VideoCapture(str(video_file))
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        frames = []
        heatmaps = []
        flip = self.augment and np.random.random() > 0.5

        for i in range(self.n_frames):
            frame_idx = start_frame + i
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                # Pad with zeros if frame not available
                frame = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)

            # Resize to model input
            frame = cv2.resize(frame, (self.input_width, self.input_height))
            if flip:
                frame = cv2.flip(frame, 1)
            frames.append(frame.astype(np.float32) / 255.0)

            # Generate heatmap target
            ann = annotations.get(frame_idx, (0, 0, 0))
            vis, ax, ay = ann
            # Scale annotation coordinates to model resolution
            sx = ax * self.input_width / orig_w if vis else 0
            sy = ay * self.input_height / orig_h if vis else 0
            if flip and vis:
                sx = self.input_width - sx
            heatmaps.append(self._generate_heatmap(sx, sy, vis > 0))

        cap.release()

        # Stack: (H, W, 9) -> (9, H, W) for input
        stacked_frames = np.concatenate(frames, axis=2)
        input_tensor = torch.from_numpy(stacked_frames).permute(2, 0, 1)

        # Heatmaps: (3, H, W) target
        target_tensor = torch.from_numpy(np.stack(heatmaps, axis=0))

        return input_tensor, target_tensor


def train(config_path: str = "training/configs/tracknet.yaml") -> None:
    """Train TrackNetV2 on squash ball dataset."""
    config = yaml.safe_load(Path(config_path).read_text())

    print(f"TrackNet training config: {config_path}")
    print(f"  Input: {config['input_width']}x{config['input_height']}")
    print(f"  Epochs: {config['epochs']}, Batch: {config['batch_size']}")

    # Device
    if config.get("device"):
        device = torch.device(config["device"])
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"  Device: {device}")

    # Datasets
    train_dataset = BallDataset(
        config["train_dir"],
        input_width=config["input_width"],
        input_height=config["input_height"],
        sigma=config.get("heatmap_sigma", 2.5),
        augment=True,
    )
    val_dataset = BallDataset(
        config["val_dir"],
        input_width=config["input_width"],
        input_height=config["input_height"],
        sigma=config.get("heatmap_sigma", 2.5),
        augment=False,
    )

    if len(train_dataset) == 0:
        print(
            "\nNo training data found."
            f"\nExpected structure at {config['train_dir']}:"
            "\n  match_001/"
            "\n    video.mp4"
            "\n    annotations.csv"
            "\n"
            "\nTo create annotations, run:"
            "\n  PYTHONPATH=src python training/scripts/annotate_ball.py <video.mp4>"
        )
        return

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config.get("workers", 4),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config.get("workers", 4),
        pin_memory=True,
    ) if len(val_dataset) > 0 else None

    # Model
    import sys
    sys.path.insert(0, "src")
    from ball.tracknet import TrackNet

    model = TrackNet(n_channels=9, n_classes=config.get("n_output_frames", 3))
    param_count = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {param_count:,}")

    # Load pretrained weights for transfer learning
    pretrained = config.get("pretrained_weights")
    if pretrained and Path(pretrained).exists():
        checkpoint = torch.load(pretrained, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"  Loaded pretrained weights: {pretrained}")
        if missing:
            print(f"    {len(missing)} missing keys")

    model = model.to(device)

    # Loss + optimizer
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0]).to(device))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    # Scheduler
    if config.get("scheduler") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config["epochs"]
        )
    else:
        scheduler = None

    # Output
    output_dir = Path(config["checkpoint_dir"]) / config["experiment_name"]
    output_dir.mkdir(parents=True, exist_ok=True)

    # Training loop
    best_f1 = 0.0
    patience_counter = 0
    patience = config.get("patience", 15)

    for epoch in range(config["epochs"]):
        # Train
        model.train()
        train_loss = 0.0
        for _batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validate
        val_metrics = {"loss": 0, "tp": 0, "fp": 0, "fn": 0}
        if val_loader:
            model.eval()
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs = inputs.to(device)
                    targets = targets.to(device)
                    outputs = model(inputs)
                    val_metrics["loss"] += criterion(outputs, targets).item()

                    # Detection metrics (per-frame)
                    preds = torch.sigmoid(outputs)
                    for b in range(preds.shape[0]):
                        for f in range(preds.shape[1]):
                            pred_map = preds[b, f].cpu().numpy()
                            target_map = targets[b, f].cpu().numpy()
                            has_pred = pred_map.max() > 0.5
                            has_target = target_map.max() > 0.5

                            if has_pred and has_target:
                                # Check if prediction is close to target
                                py, px = np.unravel_index(pred_map.argmax(), pred_map.shape)
                                ty, tx = np.unravel_index(target_map.argmax(), target_map.shape)
                                dist = ((px - tx) ** 2 + (py - ty) ** 2) ** 0.5
                                if dist < 5:  # within 5px at model resolution
                                    val_metrics["tp"] += 1
                                else:
                                    val_metrics["fp"] += 1
                                    val_metrics["fn"] += 1
                            elif has_pred and not has_target:
                                val_metrics["fp"] += 1
                            elif not has_pred and has_target:
                                val_metrics["fn"] += 1

            val_metrics["loss"] /= len(val_loader)

        tp, fp, fn = val_metrics["tp"], val_metrics["fp"], val_metrics["fn"]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        if scheduler:
            scheduler.step()

        # Log
        lr = optimizer.param_groups[0]["lr"]
        val_str = ""
        if val_loader:
            val_str = f" | val_loss={val_metrics['loss']:.4f} P={precision:.3f} R={recall:.3f} F1={f1:.3f}"
        print(
            f"  Epoch {epoch + 1}/{config['epochs']}: "
            f"train_loss={train_loss:.4f}{val_str} lr={lr:.6f}"
        )

        # Save best model
        if f1 > best_f1:
            best_f1 = f1
            patience_counter = 0
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch + 1, "f1": f1},
                output_dir / "best.pt",
            )
            print(f"    -> New best F1={f1:.4f}, saved to {output_dir / 'best.pt'}")
        else:
            patience_counter += 1

        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch + 1},
                output_dir / f"epoch_{epoch + 1}.pt",
            )

        # Early stopping
        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch + 1} (no improvement for {patience} epochs)")
            break

    # Save final model
    torch.save(
        {"model_state_dict": model.state_dict(), "epoch": config["epochs"]},
        output_dir / "last.pt",
    )
    print(f"\nTraining complete. Best F1={best_f1:.4f}")
    print(f"  Best model: {output_dir / 'best.pt'}")
    print(f"  Last model: {output_dir / 'last.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TrackNetV2 for squash ball detection")
    parser.add_argument("--config", default="training/configs/tracknet.yaml")
    args = parser.parse_args()
    train(args.config)
