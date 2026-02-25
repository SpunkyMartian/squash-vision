"""Team/player classification by jersey color.

Assigns consistent Player A / Player B labels by analyzing the
dominant jersey color of each tracked player's bounding box crops.
Uses K-means clustering for robust color separation.
"""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from core.constants import PlayerLabel


def _extract_jersey_features(frame: np.ndarray, bbox: np.ndarray) -> np.ndarray | None:
    """Extract mean HSV color from the jersey region of a bounding box.

    Crops the upper 40% of the bounding box (jersey area) with 15% side
    margins to avoid background bleed, then returns mean HSV values.
    """
    x1, y1, x2, y2 = bbox.astype(int)
    jersey_y2 = y1 + int((y2 - y1) * 0.4)
    w = x2 - x1
    margin = int(w * 0.15)
    crop = frame[
        max(0, y1) : max(0, jersey_y2),
        max(0, x1 + margin) : max(0, x2 - margin),
    ]

    if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return hsv.mean(axis=(0, 1)).astype(np.float32)


class TeamClassifier:
    """Classifies players into Player A / Player B by jersey color.

    Uses K-means clustering (k=2) on HSV jersey colors to find two
    player clusters. Player A is assigned to the darker cluster (lower V),
    Player B to the lighter/more colorful cluster.

    Works reliably when players wear contrasting colors (standard in PSA).
    """

    def __init__(self, n_samples: int = 30):
        """
        Args:
            n_samples: Number of frames to sample for color analysis.
        """
        self.n_samples = n_samples
        self.cluster_centers: np.ndarray | None = None

    def classify(
        self,
        frames: list[np.ndarray],
        tracked_detections: dict[int, sv.Detections],
    ) -> dict[int, PlayerLabel]:
        """Determine which track ID corresponds to which player.

        Collects jersey crops from sampled frames, runs K-means (k=2) to find
        two color clusters, then assigns each track ID to its nearest cluster.
        Player A = darker cluster, Player B = lighter cluster.

        Args:
            frames: List of video frames (BGR numpy arrays).
            tracked_detections: Frame index → tracked sv.Detections.

        Returns:
            Mapping of track_id → PlayerLabel.
        """
        # Collect features: (track_id, hsv_features) pairs
        all_features: list[np.ndarray] = []
        feature_track_ids: list[int] = []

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
                features = _extract_jersey_features(frame, detections.xyxy[i])
                if features is not None:
                    all_features.append(features)
                    feature_track_ids.append(track_id)

        if len(all_features) < 4:
            return {}

        # K-means with k=2 to find two player color clusters
        features_array = np.array(all_features, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(
            features_array, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS
        )
        self.cluster_centers = centers

        # Assign Player A to darker cluster (lower V value)
        player_a_cluster = 0 if centers[0][2] < centers[1][2] else 1

        # For each track ID, determine its dominant cluster
        track_votes: dict[int, list[int]] = {}
        for tid, label in zip(feature_track_ids, labels.flatten(), strict=False):
            if tid not in track_votes:
                track_votes[tid] = []
            track_votes[tid].append(int(label))

        label_map: dict[int, PlayerLabel] = {}
        for tid, votes in track_votes.items():
            # Majority vote
            dominant_cluster = max(set(votes), key=votes.count)
            if dominant_cluster == player_a_cluster:
                label_map[tid] = PlayerLabel.PLAYER_A
            else:
                label_map[tid] = PlayerLabel.PLAYER_B

        return label_map

    def classify_single(self, frame: np.ndarray, bbox: np.ndarray) -> PlayerLabel | None:
        """Classify a single detection using previously fitted clusters.

        Must call `classify()` first to fit the K-means clusters.

        Args:
            frame: Video frame (BGR numpy array).
            bbox: Bounding box [x1, y1, x2, y2].

        Returns:
            PlayerLabel or None if clusters are not fitted or features fail.
        """
        if self.cluster_centers is None:
            return None

        features = _extract_jersey_features(frame, bbox)
        if features is None:
            return None

        dists = np.linalg.norm(self.cluster_centers - features, axis=1)
        nearest = int(np.argmin(dists))

        # Same logic: darker cluster = Player A
        player_a_cluster = 0 if self.cluster_centers[0][2] < self.cluster_centers[1][2] else 1

        return PlayerLabel.PLAYER_A if nearest == player_a_cluster else PlayerLabel.PLAYER_B
