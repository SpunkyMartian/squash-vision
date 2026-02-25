"""Video annotation with detection overlays.

Draws bounding boxes, player labels, ball trails, mini-map,
speed indicators, and heat map overlays on video frames.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from core.constants import PlayerLabel
from core.court import court_position_to_pixel, render_court
from core.models import BallDetection, CourtPosition


class VideoAnnotator:
    """Annotates video frames with tracking and analytics overlays.

    Combines multiple annotation layers:
    - Bounding boxes and labels for players
    - Ball position and trail
    - Mini-map (2D court view) in corner
    - Speed indicators
    - Heat map overlay
    """

    def __init__(
        self,
        show_boxes: bool = True,
        show_labels: bool = True,
        show_ball_trail: bool = True,
        show_minimap: bool = True,
        show_speed: bool = True,
        minimap_scale: int = 40,
        minimap_position: str = "bottom_right",
        ball_trail_length: int = 30,
    ):
        self.show_boxes = show_boxes
        self.show_labels = show_labels
        self.show_ball_trail = show_ball_trail
        self.show_minimap = show_minimap
        self.show_speed = show_speed
        self.minimap_scale = minimap_scale
        self.minimap_position = minimap_position
        self.ball_trail_length = ball_trail_length

        # Supervision annotators
        self._box_annotator = sv.BoundingBoxAnnotator(thickness=2)
        self._label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)
        self._trace_annotator = sv.TraceAnnotator(
            thickness=2,
            trace_length=60,
        )

        # Ball trail buffer
        self._ball_trail: list[tuple[int, int]] = []

        # Player colors
        self.player_colors = {
            PlayerLabel.PLAYER_A: (0, 165, 255),  # orange
            PlayerLabel.PLAYER_B: (255, 165, 0),  # blue
        }

    def annotate_frame(
        self,
        frame: np.ndarray,
        detections: sv.Detections | None = None,
        ball: BallDetection | None = None,
        court_positions: dict[str, CourtPosition] | None = None,
        labels: list[str] | None = None,
        speeds: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Annotate a single frame with all enabled overlays.

        Args:
            frame: BGR frame to annotate.
            detections: Player detections (sv.Detections with tracker_id).
            ball: Ball detection for this frame.
            court_positions: Player label → court position mapping.
            labels: Text labels for each detection.
            speeds: Player label → speed (km/h) mapping.

        Returns:
            Annotated BGR frame.
        """
        annotated = frame.copy()

        # Player bounding boxes and labels
        if detections is not None and len(detections) > 0:
            if self.show_boxes:
                annotated = self._box_annotator.annotate(annotated, detections)

            if self.show_labels and labels:
                annotated = self._label_annotator.annotate(
                    annotated, detections, labels=labels
                )

        # Ball position and trail
        if ball is not None and self.show_ball_trail:
            self._ball_trail.append((int(ball.x), int(ball.y)))
            if len(self._ball_trail) > self.ball_trail_length:
                self._ball_trail.pop(0)

            # Draw trail
            for i in range(1, len(self._ball_trail)):
                alpha = i / len(self._ball_trail)
                color = (0, int(255 * alpha), int(255 * (1 - alpha)))
                thickness = max(1, int(3 * alpha))
                cv2.line(
                    annotated,
                    self._ball_trail[i - 1],
                    self._ball_trail[i],
                    color,
                    thickness,
                    cv2.LINE_AA,
                )

            # Draw ball
            cv2.circle(annotated, (int(ball.x), int(ball.y)), 5, (0, 255, 255), -1)
            cv2.circle(annotated, (int(ball.x), int(ball.y)), 7, (0, 255, 255), 1)

        # Mini-map
        if self.show_minimap and court_positions:
            minimap = self._render_minimap(court_positions)
            annotated = self._overlay_minimap(annotated, minimap)

        # Speed indicators
        if self.show_speed and speeds and detections is not None:
            annotated = self._draw_speed_labels(annotated, detections, speeds)

        return annotated

    def _render_minimap(
        self,
        court_positions: dict[str, CourtPosition],
    ) -> np.ndarray:
        """Render a small court mini-map with player positions."""
        court = render_court(scale=self.minimap_scale)

        for label_str, pos in court_positions.items():
            px, py = court_position_to_pixel(pos.x, pos.y, self.minimap_scale)
            label = PlayerLabel(label_str) if label_str in PlayerLabel.__members__.values() else None
            color = self.player_colors.get(label, (200, 200, 200)) if label else (200, 200, 200)
            cv2.circle(court, (px, py), 6, color, -1)
            cv2.circle(court, (px, py), 8, (255, 255, 255), 1)

        return court

    def _overlay_minimap(
        self,
        frame: np.ndarray,
        minimap: np.ndarray,
    ) -> np.ndarray:
        """Overlay the mini-map onto the video frame."""
        fh, fw = frame.shape[:2]
        mh, mw = minimap.shape[:2]
        margin = 10

        if self.minimap_position == "bottom_right":
            y1 = fh - mh - margin
            x1 = fw - mw - margin
        elif self.minimap_position == "bottom_left":
            y1 = fh - mh - margin
            x1 = margin
        elif self.minimap_position == "top_right":
            y1 = margin
            x1 = fw - mw - margin
        else:
            y1 = margin
            x1 = margin

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (x1 - 2, y1 - 2),
            (x1 + mw + 2, y1 + mh + 2),
            (0, 0, 0),
            -1,
        )
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)

        frame[y1 : y1 + mh, x1 : x1 + mw] = minimap

        return frame

    def _draw_speed_labels(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        speeds: dict[str, float],
    ) -> np.ndarray:
        """Draw speed indicators near player detections."""
        # This is a simplified version — in practice you'd match
        # tracker IDs to player labels
        for label_str, speed_kmh in speeds.items():
            if speed_kmh > 0.5:  # only show if moving
                text = f"{speed_kmh:.1f} km/h"
                # Position text in top-left of frame for now
                y_offset = 30 if label_str == PlayerLabel.PLAYER_A.value else 60
                cv2.putText(
                    frame,
                    f"{label_str}: {text}",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
        return frame

    def write_annotated_video(
        self,
        input_path: str | Path,
        output_path: str | Path,
        frame_annotations: dict[int, dict],
        progress: bool = True,
    ) -> None:
        """Write a fully annotated video file.

        Args:
            input_path: Source video path.
            output_path: Output MP4 path.
            frame_annotations: frame_idx → annotation data dict.
            progress: Show progress bar.
        """
        video_info = sv.VideoInfo.from_video_path(str(input_path))
        frame_gen = sv.get_video_frames_generator(str(input_path))

        if progress:
            from tqdm import tqdm

            frame_gen = tqdm(frame_gen, total=video_info.total_frames, desc="Writing video")

        with sv.VideoSink(str(output_path), video_info) as sink:
            for idx, frame in enumerate(frame_gen):
                ann = frame_annotations.get(idx, {})
                annotated = self.annotate_frame(
                    frame,
                    detections=ann.get("detections"),
                    ball=ann.get("ball"),
                    court_positions=ann.get("court_positions"),
                    labels=ann.get("labels"),
                    speeds=ann.get("speeds"),
                )
                sink.write_frame(annotated)
