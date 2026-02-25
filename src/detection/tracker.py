"""Player tracking using BoT-SORT via Ultralytics.

Tracks two players across frames, maintaining consistent IDs
through occlusions using motion prediction + appearance ReID.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import supervision as sv
from ultralytics import YOLO

from core.constants import PlayerLabel
from core.models import BoundingBox, PlayerDetection, PlayerTrack
from detection.detector import PERSON_CLASS_ID


class PlayerTracker:
    """Tracks players across video frames using BoT-SORT.

    Uses YOLO11's built-in tracking with BoT-SORT for motion + appearance
    based multi-object tracking. Maintains consistent player IDs through
    occlusions by leveraging ReID embeddings.
    """

    def __init__(
        self,
        model_path: str = "yolo11m.pt",
        confidence: float = 0.5,
        tracker_config: str = "botsort.yaml",
        device: str | None = None,
    ):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.tracker_config = tracker_config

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

    def track_video(
        self,
        video_path: str | Path,
        fps: float | None = None,
        progress: bool = True,
    ) -> dict[int, sv.Detections]:
        """Run tracking on a full video.

        Args:
            video_path: Path to the input video.
            fps: Video FPS (auto-detected if None).
            progress: Show progress bar.

        Returns:
            Dictionary mapping frame index to tracked detections.
            Each detection includes tracker_id in sv.Detections.
        """
        video_path = str(video_path)
        video_info = sv.VideoInfo.from_video_path(video_path)
        if fps is None:
            fps = video_info.fps

        frame_generator = sv.get_video_frames_generator(video_path)
        results: dict[int, sv.Detections] = {}

        if progress:
            from tqdm import tqdm

            frame_generator = tqdm(
                frame_generator,
                total=video_info.total_frames,
                desc="Tracking players",
            )

        for idx, frame in enumerate(frame_generator):
            tracked = self.model.track(
                frame,
                conf=self.confidence,
                classes=[PERSON_CLASS_ID],
                tracker=self.tracker_config,
                device=self.device,
                persist=True,
                verbose=False,
            )[0]

            detections = sv.Detections.from_ultralytics(tracked)

            # Keep only top 2 by confidence
            if len(detections) > 2:
                confidence_order = np.argsort(-detections.confidence)
                detections = detections[confidence_order[:2]]

            results[idx] = detections

        return results

    @staticmethod
    def build_player_tracks(
        tracked_frames: dict[int, sv.Detections],
        fps: float,
        label_map: dict[int, PlayerLabel] | None = None,
    ) -> dict[int, PlayerTrack]:
        """Build PlayerTrack objects from frame-by-frame tracking results.

        Args:
            tracked_frames: Output of track_video().
            fps: Video frames per second.
            label_map: Optional mapping of tracker_id → PlayerLabel.
                       If None, the two most frequent track IDs are assigned
                       PLAYER_A and PLAYER_B automatically.

        Returns:
            Dictionary mapping track_id to PlayerTrack.
        """
        # Collect all detections per track ID
        tracks: dict[int, list[PlayerDetection]] = {}

        for frame_idx, detections in tracked_frames.items():
            if detections.tracker_id is None:
                continue

            timestamp_ms = (frame_idx / fps) * 1000.0

            for i in range(len(detections)):
                track_id = int(detections.tracker_id[i])
                bbox = detections.xyxy[i]
                conf = float(detections.confidence[i])

                detection = PlayerDetection(
                    frame_idx=frame_idx,
                    timestamp_ms=timestamp_ms,
                    bbox=BoundingBox(
                        x1=float(bbox[0]),
                        y1=float(bbox[1]),
                        x2=float(bbox[2]),
                        y2=float(bbox[3]),
                    ),
                    confidence=conf,
                )

                if track_id not in tracks:
                    tracks[track_id] = []
                tracks[track_id].append(detection)

        # Assign labels: most frequent track IDs become Player A and B
        if label_map is None:
            sorted_tracks = sorted(tracks.keys(), key=lambda k: len(tracks[k]), reverse=True)
            label_map = {}
            if len(sorted_tracks) >= 1:
                label_map[sorted_tracks[0]] = PlayerLabel.PLAYER_A
            if len(sorted_tracks) >= 2:
                label_map[sorted_tracks[1]] = PlayerLabel.PLAYER_B

        # Build PlayerTrack objects
        player_tracks: dict[int, PlayerTrack] = {}
        for track_id, detection_list in tracks.items():
            label = label_map.get(track_id)
            if label is None:
                continue  # skip non-player tracks (referee, etc.)

            # Set label on each detection
            for det in detection_list:
                det.label = label

            player_tracks[track_id] = PlayerTrack(
                track_id=track_id,
                label=label,
                detections=sorted(detection_list, key=lambda d: d.frame_idx),
            )

        return player_tracks
