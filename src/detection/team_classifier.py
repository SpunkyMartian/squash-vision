"""Team/player classification by jersey color.

Assigns consistent Player A / Player B labels by analyzing the
dominant jersey color of each tracked player's bounding box crops.
"""

from __future__ import annotations

import numpy as np
import supervision as sv

from core.constants import PlayerLabel


class TeamClassifier:
    """Classifies players into Player A / Player B by jersey color.

    Uses color histogram analysis on the upper body region of
    each player's bounding box to distinguish between the two players.
    Works reliably when players wear contrasting colors (standard in PSA).
    """

    def __init__(self, n_samples: int = 30):
        """
        Args:
            n_samples: Number of frames to sample for color analysis.
        """
        self.n_samples = n_samples

    def classify(
        self,
        frames: list[np.ndarray],
        tracked_detections: dict[int, sv.Detections],
    ) -> dict[int, PlayerLabel]:
        """Determine which track ID corresponds to which player.

        Samples crops from multiple frames, computes average color
        features per track, and assigns labels based on color difference.

        Args:
            frames: List of video frames (BGR numpy arrays).
            tracked_detections: Frame index → tracked sv.Detections.

        Returns:
            Mapping of track_id → PlayerLabel.
        """
        # Collect color features per track ID
        track_colors: dict[int, list[np.ndarray]] = {}

        # Sample evenly across the video
        frame_indices = sorted(tracked_detections.keys())
        if len(frame_indices) > self.n_samples:
            step = len(frame_indices) // self.n_samples
            frame_indices = frame_indices[::step]

        for frame_idx in frame_indices:
            if frame_idx >= len(frames):
                continue

            frame = frames[frame_idx]
            detections = tracked_detections[frame_idx]

            if detections.tracker_id is None:
                continue

            for i in range(len(detections)):
                track_id = int(detections.tracker_id[i])
                bbox = detections.xyxy[i].astype(int)

                # Crop upper body (top 40% of bounding box — jersey area)
                x1, y1, x2, y2 = bbox
                jersey_y2 = y1 + int((y2 - y1) * 0.4)
                crop = frame[max(0, y1) : max(0, jersey_y2), max(0, x1) : max(0, x2)]

                if crop.size == 0:
                    continue

                # Compute mean color in HSV (more robust to lighting)
                import cv2

                hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                mean_color = hsv_crop.mean(axis=(0, 1))

                if track_id not in track_colors:
                    track_colors[track_id] = []
                track_colors[track_id].append(mean_color)

        # Average color per track
        track_avg_colors: dict[int, np.ndarray] = {}
        for track_id, colors in track_colors.items():
            if colors:
                track_avg_colors[track_id] = np.mean(colors, axis=0)

        # Assign labels: sort by hue to get consistent assignment
        sorted_tracks = sorted(
            track_avg_colors.keys(),
            key=lambda k: track_avg_colors[k][0],  # sort by hue
        )

        label_map: dict[int, PlayerLabel] = {}
        if len(sorted_tracks) >= 1:
            label_map[sorted_tracks[0]] = PlayerLabel.PLAYER_A
        if len(sorted_tracks) >= 2:
            label_map[sorted_tracks[1]] = PlayerLabel.PLAYER_B

        return label_map
