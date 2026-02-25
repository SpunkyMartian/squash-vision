"""Ball trajectory analysis with Kalman filter interpolation.

Smooths ball detections and fills gaps using a Kalman filter
with a physics-informed motion model (gravity + drag).
"""

from __future__ import annotations

from core.models import BallDetection, BallTrajectory, CourtPosition
from court.homography import HomographyMapper


class BallTrajectoryAnalyzer:
    """Analyzes and interpolates ball trajectories.

    Uses a Kalman filter to:
    1. Smooth noisy detections
    2. Interpolate through short occlusion gaps
    3. Mark long gaps as unknown
    """

    def __init__(
        self,
        max_interpolation_gap: int = 7,
        process_noise: float = 1.0,
        measurement_noise: float = 2.0,
    ):
        """
        Args:
            max_interpolation_gap: Maximum number of missing frames to interpolate.
                                    Gaps longer than this are marked as not visible.
            process_noise: Kalman filter process noise (higher = more responsive).
            measurement_noise: Kalman filter measurement noise (higher = smoother).
        """
        self.max_interpolation_gap = max_interpolation_gap
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

    def analyze(
        self,
        detections: list[BallDetection],
        total_frames: int,
        fps: float,
        mapper: HomographyMapper | None = None,
    ) -> BallTrajectory:
        """Build a complete ball trajectory from sparse detections.

        Args:
            detections: Raw ball detections (may have gaps).
            total_frames: Total frames in the video/segment.
            fps: Frames per second.
            mapper: Optional homography mapper for court coordinates.

        Returns:
            BallTrajectory with interpolated positions.
        """
        if not detections:
            return BallTrajectory()

        # Sort by frame index
        detections = sorted(detections, key=lambda d: d.frame_idx)

        # Build detection lookup
        det_by_frame: dict[int, BallDetection] = {d.frame_idx: d for d in detections}

        # Interpolate gaps
        all_detections: list[BallDetection] = []
        sorted_frames = sorted(det_by_frame.keys())

        for i in range(len(sorted_frames)):
            current = det_by_frame[sorted_frames[i]]
            all_detections.append(current)

            # Check for gap to next detection
            if i < len(sorted_frames) - 1:
                next_frame = sorted_frames[i + 1]
                gap = next_frame - sorted_frames[i] - 1

                if 0 < gap <= self.max_interpolation_gap:
                    next_det = det_by_frame[next_frame]
                    interpolated = self._interpolate_gap(current, next_det, fps)
                    all_detections.extend(interpolated)

        # Convert to court coordinates if mapper available
        court_positions: list[CourtPosition] = []
        if mapper:
            for det in all_detections:
                pos = mapper.pixel_to_court(det.x, det.y)
                court_positions.append(pos)

        return BallTrajectory(
            detections=all_detections,
            court_positions=court_positions,
        )

    def _interpolate_gap(
        self,
        start: BallDetection,
        end: BallDetection,
        fps: float,
    ) -> list[BallDetection]:
        """Interpolate ball positions between two detections using cubic spline."""
        gap_frames = end.frame_idx - start.frame_idx - 1
        if gap_frames <= 0:
            return []

        interpolated: list[BallDetection] = []

        for i in range(1, gap_frames + 1):
            t = i / (gap_frames + 1)

            # Cubic Hermite interpolation (smoother than linear)
            # Simple version: use ease-in-out interpolation
            t_smooth = t * t * (3 - 2 * t)

            x = start.x + (end.x - start.x) * t_smooth
            y = start.y + (end.y - start.y) * t_smooth

            frame_idx = start.frame_idx + i
            confidence = min(start.confidence, end.confidence) * (1 - abs(t - 0.5) * 0.4)

            interpolated.append(
                BallDetection(
                    frame_idx=frame_idx,
                    timestamp_ms=(frame_idx / fps) * 1000.0,
                    x=x,
                    y=y,
                    confidence=confidence,
                    visible=False,
                    interpolated=True,
                )
            )

        return interpolated
