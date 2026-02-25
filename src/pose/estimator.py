"""Pose estimation using YOLO11-Pose.

Phase 2 module for extracting player body keypoints.
Used for split-step detection, shot classification,
and movement analysis.
"""

from __future__ import annotations

import numpy as np
from ultralytics import YOLO


class PoseEstimator:
    """Estimates player poses using YOLO11-Pose.

    Detects 17 COCO keypoints per player:
    nose, eyes, ears, shoulders, elbows, wrists,
    hips, knees, ankles.
    """

    # COCO keypoint indices
    NOSE = 0
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16

    def __init__(
        self,
        model_path: str = "yolo11m-pose.pt",
        confidence: float = 0.5,
        device: str | None = None,
    ):
        self.model = YOLO(model_path)
        self.confidence = confidence

        if device:
            self.device = device
        else:
            import torch

            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"

    def estimate(self, frame: np.ndarray) -> list[np.ndarray]:
        """Estimate poses for all detected persons in a frame.

        Args:
            frame: BGR image (H, W, 3).

        Returns:
            List of keypoint arrays, each shape (17, 3) where
            columns are (x, y, confidence).
        """
        results = self.model(
            frame,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )[0]

        keypoints_list = []
        if results.keypoints is not None:
            for kps in results.keypoints.data:
                keypoints_list.append(kps.cpu().numpy())

        return keypoints_list

    def detect_split_step(self, keypoints: np.ndarray) -> bool:
        """Detect if a player is in a split-step position.

        A split step is characterized by both feet being
        roughly shoulder-width apart with bent knees.

        Args:
            keypoints: (17, 3) keypoint array.

        Returns:
            True if split-step detected.
        """
        left_ankle = keypoints[self.LEFT_ANKLE]
        right_ankle = keypoints[self.RIGHT_ANKLE]
        left_knee = keypoints[self.LEFT_KNEE]
        right_knee = keypoints[self.RIGHT_KNEE]
        left_hip = keypoints[self.LEFT_HIP]
        right_hip = keypoints[self.RIGHT_HIP]

        # Check confidence
        if any(kp[2] < 0.3 for kp in [left_ankle, right_ankle, left_knee, right_knee]):
            return False

        # Feet width (should be >= shoulder width)
        feet_width = abs(left_ankle[0] - right_ankle[0])
        shoulder_width = abs(
            keypoints[self.LEFT_SHOULDER][0] - keypoints[self.RIGHT_SHOULDER][0]
        )

        if feet_width < shoulder_width * 0.8:
            return False

        # Knee bend detection: knee should be between hip and ankle vertically
        # and slightly in front (lower y in image = higher physically)
        left_bend = left_hip[1] < left_knee[1] < left_ankle[1]
        right_bend = right_hip[1] < right_knee[1] < right_ankle[1]

        return left_bend and right_bend
