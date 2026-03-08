"""TrackNetV2 ball detection for squash.

U-Net heatmap detector that takes 3 consecutive frames (9-channel input)
and outputs per-frame probability heatmaps of the ball position.

Architecture matches WASB-SBDT's TrackNetV2 exactly for pre-trained weight
compatibility (tennis/badminton transfer learning).

Reference: github.com/nttcom/WASB-SBDT
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from core.models import BallDetection

# ---------- U-Net building blocks (WASB-SBDT compatible) ----------


class DoubleConv(nn.Module):
    """Two convolution blocks: (Conv3x3 -> ReLU -> BN) x 2."""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None):
        super().__init__()
        mid = mid_channels or out_channels
        # bn_first=False ordering: Conv -> ReLU -> BN
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(mid),
            nn.Conv2d(mid, out_channels, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class TripleConv(nn.Module):
    """Three convolution blocks: (Conv3x3 -> ReLU -> BN) x 3."""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None):
        super().__init__()
        mid = mid_channels or out_channels
        self.triple_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(mid),
            nn.Conv2d(mid, mid, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(mid),
            nn.Conv2d(mid, out_channels, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.triple_conv(x)


class Down(nn.Module):
    """Downsample: MaxPool -> DoubleConv or TripleConv."""

    def __init__(self, n: int, in_channels: int, out_channels: int):
        super().__init__()
        conv = DoubleConv(in_channels, out_channels) if n == 2 else TripleConv(in_channels, out_channels)
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), conv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upsample + skip connection + convolution."""

    def __init__(self, n: int, in1_channels: int, in2_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        conv_cls = DoubleConv if n == 2 else TripleConv
        self.conv = conv_cls(in1_channels + in2_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """1x1 convolution output layer."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


# ---------- TrackNetV2 model ----------


class TrackNet(nn.Module):
    """TrackNetV2 U-Net ball detector.

    Takes 3 consecutive RGB frames (concatenated as 9-channel input)
    and outputs heatmaps for ball position in each frame.

    Architecture matches WASB-SBDT's TrackNetV2 for pre-trained weight loading.

    Input: (B, 9, H, W) — 3 frames x 3 RGB channels
    Output: (B, 3, H, W) — heatmap per frame (use last frame for current detection)
    """

    INPUT_HEIGHT = 288
    INPUT_WIDTH = 512

    def __init__(self, n_channels: int = 9, n_classes: int = 3):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        # Encoder
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(2, 64, 128)
        self.down2 = Down(3, 128, 256)
        self.down3 = Down(3, 256, 512)

        # Decoder with skip connections
        self.up1 = Up(3, 512, 256, 256)
        self.up2 = Up(2, 256, 128, 128)
        self.up3 = Up(2, 128, 64, 64)
        self.outc = OutConv(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder with skip connections
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        # Decoder
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        logits = self.outc(x)
        return logits


# ---------- Inference wrapper ----------


class TrackNetDetector:
    """Inference wrapper for TrackNet ball detection.

    Handles frame preprocessing, model inference, and
    heatmap -> ball position extraction.
    """

    def __init__(
        self,
        model_path: str | Path,
        confidence: float = 0.5,
        device: str | None = None,
    ):
        if device:
            self.device = torch.device(device)
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.model = TrackNet(n_channels=9, n_classes=3)
        self._load_weights(model_path)
        self.model.to(self.device)
        self.model.eval()

        self.confidence = confidence
        self._frame_buffer: list[np.ndarray] = []

    def _load_weights(self, model_path: str | Path) -> None:
        """Load weights from either WASB-SBDT checkpoint or raw state_dict."""
        checkpoint = torch.load(str(model_path), map_location="cpu", weights_only=False)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            # WASB-SBDT format
            state_dict = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and any(k.startswith("inc.") for k in checkpoint):
            # Raw state_dict
            state_dict = checkpoint
        else:
            # Try as raw state_dict
            state_dict = checkpoint

        # Load with strict=False to handle minor mismatches
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"  Warning: {len(missing)} missing keys (expected for fine-tuning)")
        if unexpected:
            print(f"  Warning: {len(unexpected)} unexpected keys")

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Resize and normalize a frame for TrackNet input."""
        resized = cv2.resize(frame, (TrackNet.INPUT_WIDTH, TrackNet.INPUT_HEIGHT))
        return resized.astype(np.float32) / 255.0

    def reset(self) -> None:
        """Reset frame buffer (call on camera cuts)."""
        self._frame_buffer.clear()

    def detect(
        self,
        frame: np.ndarray,
        frame_idx: int,
        fps: float,
    ) -> BallDetection | None:
        """Detect the ball in a frame.

        Requires at least 3 frames to have been fed (maintains an internal buffer).

        Args:
            frame: BGR frame (H, W, 3).
            frame_idx: Frame index in the video.
            fps: Video FPS for timestamp calculation.

        Returns:
            BallDetection if ball found above confidence, else None.
        """
        processed = self._preprocess_frame(frame)
        self._frame_buffer.append(processed)

        if len(self._frame_buffer) > 3:
            self._frame_buffer.pop(0)

        if len(self._frame_buffer) < 3:
            return None

        # Stack 3 frames -> (H, W, 9) -> (1, 9, H, W)
        stacked = np.concatenate(self._frame_buffer, axis=2)
        tensor = torch.from_numpy(stacked).permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            heatmaps = self.model(tensor)

        # Use the last frame's heatmap (index 2) for current ball position
        heatmap = torch.sigmoid(heatmaps[0, -1]).cpu().numpy()
        max_val = heatmap.max()

        if max_val < self.confidence:
            return None

        # Find peak position via connected component analysis
        binary = (heatmap > self.confidence).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)

        if num_labels <= 1:  # only background
            return None

        # Find largest connected component (skip label 0 = background)
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_label = np.argmax(areas) + 1
        cx, cy = centroids[best_label]

        # Scale back to original frame dimensions
        orig_h, orig_w = frame.shape[:2]
        x_orig = float(cx) * orig_w / TrackNet.INPUT_WIDTH
        y_orig = float(cy) * orig_h / TrackNet.INPUT_HEIGHT

        # Confidence from the heatmap value at the centroid
        conf = float(heatmap[int(cy), int(cx)]) if 0 <= int(cy) < heatmap.shape[0] and 0 <= int(cx) < heatmap.shape[1] else float(max_val)

        return BallDetection(
            frame_idx=frame_idx,
            timestamp_ms=(frame_idx / fps) * 1000.0,
            x=x_orig,
            y=y_orig,
            confidence=conf,
            visible=True,
            interpolated=False,
        )
