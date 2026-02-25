"""Player detection using YOLO11 via Ultralytics.

Detects players (class "person") in squash court footage.
Filters out non-player detections (referee, cleaning staff) by
area, position, and confidence thresholds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import supervision as sv
from ultralytics import YOLO

# COCO class index for "person"
PERSON_CLASS_ID = 0


class PlayerDetector:
    """Detects players in video frames using YOLO11.

    Attributes:
        model: Loaded YOLO model.
        confidence: Minimum detection confidence threshold.
        max_players: Maximum number of players to return per frame.
    """

    def __init__(
        self,
        model_path: str = "yolo11m.pt",
        confidence: float = 0.5,
        max_players: int = 2,
        device: str | None = None,
    ):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.max_players = max_players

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

    def detect(self, frame: np.ndarray) -> sv.Detections:
        """Detect players in a single frame.

        Args:
            frame: BGR image as numpy array (H, W, 3).

        Returns:
            sv.Detections filtered to person class only,
            sorted by confidence (highest first), limited to max_players.
        """
        results = self.model(
            frame,
            conf=self.confidence,
            classes=[PERSON_CLASS_ID],
            device=self.device,
            verbose=False,
        )[0]

        detections = sv.Detections.from_ultralytics(results)

        if len(detections) == 0:
            return detections

        # Filter: keep only person class
        person_mask = detections.class_id == PERSON_CLASS_ID
        detections = detections[person_mask]

        # Filter: remove very small detections (likely distant/noise)
        if detections.xyxy is not None and len(detections) > 0:
            areas = (detections.xyxy[:, 2] - detections.xyxy[:, 0]) * (
                detections.xyxy[:, 3] - detections.xyxy[:, 1]
            )
            frame_area = frame.shape[0] * frame.shape[1]
            # Players should be at least 0.5% of frame area
            min_area = frame_area * 0.005
            size_mask = areas > min_area
            detections = detections[size_mask]

        # Sort by confidence and keep top max_players
        if len(detections) > self.max_players:
            confidence_order = np.argsort(-detections.confidence)
            top_indices = confidence_order[: self.max_players]
            detections = detections[top_indices]

        return detections

    def detect_video(
        self,
        video_path: str | Path,
        progress: bool = True,
    ) -> dict[int, sv.Detections]:
        """Run detection on all frames of a video.

        Args:
            video_path: Path to the video file.
            progress: Whether to show a progress bar.

        Returns:
            Dictionary mapping frame index to detections.
        """
        frame_generator = sv.get_video_frames_generator(str(video_path))
        video_info = sv.VideoInfo.from_video_path(str(video_path))

        results: dict[int, sv.Detections] = {}

        if progress:
            from tqdm import tqdm

            frame_generator = tqdm(
                frame_generator,
                total=video_info.total_frames,
                desc="Detecting players",
            )

        for idx, frame in enumerate(frame_generator):
            detections = self.detect(frame)
            results[idx] = detections

        return results
