"""TrackNetV3-based ball detection for squash.

Heatmap-based detection network that takes 3 consecutive frames
and outputs a probability heatmap of the ball's position.
Adapted from the badminton/tennis TrackNet architecture.

This module provides the model architecture and inference wrapper.
Training is handled separately in training/scripts/train_tracknet.py.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from core.models import BallDetection


class TrackNetEncoder(nn.Module):
    """VGG-style encoder for TrackNet."""

    def __init__(self, in_channels: int = 9):
        super().__init__()
        self.layers = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.BatchNorm2d(64),
            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.BatchNorm2d(128),
            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.BatchNorm2d(256),
            # Block 4
            nn.Conv2d(256, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.BatchNorm2d(512),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TrackNetDecoder(nn.Module):
    """Deconvolution decoder for TrackNet."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            # Block 1
            nn.ConvTranspose2d(512, 256, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
            # Block 2
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            # Block 3
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            # Block 4
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(32),
            # Output
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TrackNet(nn.Module):
    """TrackNetV3-style heatmap ball detector.

    Takes 3 consecutive RGB frames (concatenated as 9-channel input)
    and outputs a single-channel heatmap where the peak indicates
    the ball's position.

    Input: (B, 9, H, W) — 3 frames × 3 RGB channels
    Output: (B, 1, H, W) — heatmap with Gaussian peak at ball position
    """

    INPUT_HEIGHT = 360
    INPUT_WIDTH = 640

    def __init__(self):
        super().__init__()
        self.encoder = TrackNetEncoder(in_channels=9)
        self.decoder = TrackNetDecoder()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class TrackNetDetector:
    """Inference wrapper for TrackNet ball detection.

    Handles frame preprocessing, model inference, and
    heatmap → ball position extraction.
    """

    def __init__(
        self,
        model_path: str | Path,
        confidence: float = 0.3,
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

        self.model = TrackNet()
        state_dict = torch.load(str(model_path), map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        self.confidence = confidence
        self._frame_buffer: list[np.ndarray] = []

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Resize and normalize a frame for TrackNet input."""
        resized = cv2.resize(frame, (TrackNet.INPUT_WIDTH, TrackNet.INPUT_HEIGHT))
        return resized.astype(np.float32) / 255.0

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

        # Stack 3 frames → (H, W, 9) → (1, 9, H, W)
        stacked = np.concatenate(self._frame_buffer, axis=2)
        tensor = torch.from_numpy(stacked).permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            heatmap = self.model(tensor)

        # Extract ball position from heatmap
        heatmap_np = heatmap.squeeze().cpu().numpy()
        max_val = heatmap_np.max()

        if max_val < self.confidence:
            return None

        # Find peak position
        y_pred, x_pred = np.unravel_index(heatmap_np.argmax(), heatmap_np.shape)

        # Scale back to original frame dimensions
        orig_h, orig_w = frame.shape[:2]
        x_orig = float(x_pred) * orig_w / TrackNet.INPUT_WIDTH
        y_orig = float(y_pred) * orig_h / TrackNet.INPUT_HEIGHT

        return BallDetection(
            frame_idx=frame_idx,
            timestamp_ms=(frame_idx / fps) * 1000.0,
            x=x_orig,
            y=y_orig,
            confidence=float(max_val),
            visible=True,
            interpolated=False,
        )
