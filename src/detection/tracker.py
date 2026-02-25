"""Player tracking using supervision ByteTrack.

Uses model.predict() for raw detections combined with supervision's
ByteTrack for standalone multi-object tracking. Handles camera cut
detection to reset tracker state when switching between overhead
and close-up views.
"""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from core.constants import PlayerLabel
from core.models import BoundingBox, PlayerDetection, PlayerTrack

# Default court region (pixel coords) for 1920x1080 PSA broadcast
DEFAULT_COURT_REGION = {
    "x_min": 250,
    "x_max": 1670,
    "y_min": 200,
    "y_max": 960,
}


def is_overhead_view(frame: np.ndarray) -> bool:
    """Detect if frame is an overhead court view (vs close-up/replay).

    Checks for the blue court color in the upper-center of the frame,
    which is characteristic of PSA glass court broadcasts.
    """
    h, w = frame.shape[:2]
    roi = frame[int(h * 0.05) : int(h * 0.3), int(w * 0.25) : int(w * 0.75)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, (100, 50, 50), (135, 255, 255))
    blue_ratio = blue_mask.sum() / (255 * blue_mask.size)
    return blue_ratio > 0.15


def is_inside_court(bbox: np.ndarray, court_region: dict[str, int]) -> bool:
    """Check if a detection bounding box is inside the court region."""
    x_center = (bbox[0] + bbox[2]) / 2
    y_bottom = bbox[3]
    return (
        court_region["x_min"] < x_center < court_region["x_max"]
        and court_region["y_min"] < y_bottom < court_region["y_max"]
    )


def filter_court_detections(
    detections: sv.Detections,
    court_region: dict[str, int],
    max_players: int = 2,
) -> sv.Detections:
    """Filter detections to court region and keep top N by area."""
    if len(detections) == 0:
        return detections

    # Filter to court region
    court_mask = np.array([is_inside_court(b, court_region) for b in detections.xyxy])
    detections = detections[court_mask]

    # Keep top N by area
    if len(detections) > max_players:
        areas = (detections.xyxy[:, 2] - detections.xyxy[:, 0]) * (
            detections.xyxy[:, 3] - detections.xyxy[:, 1]
        )
        top_idx = np.argsort(-areas)[:max_players]
        detections = detections[top_idx]

    return detections


class PlayerTracker:
    """Tracks players across video frames using supervision ByteTrack.

    Uses YOLO11's model.predict() for raw detections combined with
    supervision's standalone ByteTrack tracker. Handles camera cut
    detection and tracker resets automatically.
    """

    PERSON_CLASS_ID = 0

    def __init__(
        self,
        model_path: str = "yolo11m.pt",
        confidence: float = 0.20,
        lost_track_buffer: int = 250,
        minimum_consecutive_frames: int = 3,
        court_region: dict[str, int] | None = None,
        device: str | None = None,
    ):
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.confidence = confidence
        self.court_region = court_region or DEFAULT_COURT_REGION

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

        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=lost_track_buffer,
            minimum_matching_threshold=0.8,
            minimum_consecutive_frames=minimum_consecutive_frames,
        )

        self._was_closeup = False

    def detect_and_track(self, frame: np.ndarray) -> tuple[sv.Detections, bool]:
        """Detect and track players in a single frame.

        Returns:
            Tuple of (tracked detections, is_overhead). If not overhead,
            detections will be empty and tracker resets on next overhead frame.
        """
        overhead = is_overhead_view(frame)

        if not overhead:
            self._was_closeup = True
            return sv.Detections.empty(), False

        # Reset tracker after camera cut
        if self._was_closeup:
            self.tracker.reset()
            self._was_closeup = False

        # Detect with model.predict() — raw detections, no built-in tracking
        results = self.model.predict(
            frame,
            conf=self.confidence,
            classes=[self.PERSON_CLASS_ID],
            device=self.device,
            verbose=False,
        )[0]
        detections = sv.Detections.from_ultralytics(results)

        # Filter to court region and keep top 2
        detections = filter_court_detections(detections, self.court_region)

        # Track with ByteTrack
        detections = self.tracker.update_with_detections(detections)

        return detections, True

    def reset(self) -> None:
        """Reset tracker state."""
        self.tracker.reset()
        self._was_closeup = False

    @staticmethod
    def build_player_tracks(
        tracked_frames: dict[int, sv.Detections],
        fps: float,
        label_map: dict[int, PlayerLabel] | None = None,
    ) -> dict[str, PlayerTrack]:
        """Build PlayerTrack objects from frame-by-frame tracking results.

        Unlike the old approach that groups by track ID, this groups by
        player label (from the jersey classifier). This handles the fact
        that track IDs fragment but player identity remains stable.

        Args:
            tracked_frames: Output of detect_and_track() per frame.
            fps: Video frames per second.
            label_map: Mapping of tracker_id → PlayerLabel.

        Returns:
            Dictionary mapping player label value to PlayerTrack.
        """
        # Group detections by player label
        player_detections: dict[str, list[PlayerDetection]] = {
            PlayerLabel.PLAYER_A.value: [],
            PlayerLabel.PLAYER_B.value: [],
        }

        for frame_idx, detections in tracked_frames.items():
            if detections.tracker_id is None:
                continue

            timestamp_ms = (frame_idx / fps) * 1000.0

            for i in range(len(detections)):
                track_id = int(detections.tracker_id[i])
                label = label_map.get(track_id) if label_map else None
                if label is None:
                    continue

                bbox = detections.xyxy[i]
                detection = PlayerDetection(
                    frame_idx=frame_idx,
                    timestamp_ms=timestamp_ms,
                    bbox=BoundingBox(
                        x1=float(bbox[0]),
                        y1=float(bbox[1]),
                        x2=float(bbox[2]),
                        y2=float(bbox[3]),
                    ),
                    confidence=float(detections.confidence[i]),
                    label=label,
                )
                player_detections[label.value].append(detection)

        # Build PlayerTrack per player
        result: dict[str, PlayerTrack] = {}
        for label_val, det_list in player_detections.items():
            if not det_list:
                continue
            label = PlayerLabel(label_val)
            result[label_val] = PlayerTrack(
                track_id=0,  # aggregated across track IDs
                label=label,
                detections=sorted(det_list, key=lambda d: d.frame_idx),
            )

        return result
