"""Ball speed estimation from trajectory data.

Computes instantaneous and average ball speeds using
court-mapped positions and frame timestamps.
"""

from __future__ import annotations

import numpy as np

from core.models import BallTrajectory


class BallSpeedEstimator:
    """Estimates ball speed from court-coordinate trajectory data.

    Speed is calculated between consecutive court positions
    and smoothed using a moving average to reduce noise.
    """

    def __init__(self, smoothing_window: int = 3):
        """
        Args:
            smoothing_window: Number of frames for moving average smoothing.
        """
        self.smoothing_window = smoothing_window

    def compute_speeds_kmh(
        self,
        trajectory: BallTrajectory,
        fps: float,
    ) -> list[float]:
        """Compute per-frame ball speed in km/h.

        Args:
            trajectory: Ball trajectory with court positions.
            fps: Video frames per second.

        Returns:
            List of speeds (km/h), one per detection.
            First element is 0.0 (no prior position).
        """
        positions = trajectory.court_positions
        if len(positions) < 2:
            return [0.0] * len(positions)

        dt = 1.0 / fps  # seconds between frames
        raw_speeds: list[float] = [0.0]

        for i in range(1, len(positions)):
            dist = positions[i].distance_to(positions[i - 1])
            # Account for frame gaps in detections
            frame_gap = 1
            if i < len(trajectory.detections) and i - 1 < len(trajectory.detections):
                frame_gap = max(
                    1,
                    trajectory.detections[i].frame_idx - trajectory.detections[i - 1].frame_idx,
                )

            speed_ms = dist / (dt * frame_gap)
            speed_kmh = speed_ms * 3.6
            raw_speeds.append(speed_kmh)

        # Moving average smoothing
        if self.smoothing_window > 1:
            smoothed = np.convolve(
                raw_speeds,
                np.ones(self.smoothing_window) / self.smoothing_window,
                mode="same",
            ).tolist()
            return smoothed

        return raw_speeds

    def max_speed_kmh(self, trajectory: BallTrajectory, fps: float) -> float:
        """Get the maximum ball speed in a trajectory."""
        speeds = self.compute_speeds_kmh(trajectory, fps)
        return max(speeds) if speeds else 0.0

    def avg_speed_kmh(self, trajectory: BallTrajectory, fps: float) -> float:
        """Get the average ball speed (excluding zero/stationary)."""
        speeds = self.compute_speeds_kmh(trajectory, fps)
        moving = [s for s in speeds if s > 5.0]  # ignore near-stationary
        return float(np.mean(moving)) if moving else 0.0
