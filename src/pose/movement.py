"""Movement analysis — T-position recovery and movement patterns.

Analyzes player movement data to compute T-position dominance,
recovery time, and movement efficiency metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.constants import SERVICE_LINE_Y, T_LINE_X
from core.models import CourtPosition, PlayerTrack


@dataclass
class MovementMetrics:
    """Movement analysis results for a player."""

    avg_recovery_time_s: float = 0.0
    avg_distance_from_t: float = 0.0
    t_dominance_pct: float = 0.0
    total_distance_m: float = 0.0
    avg_speed_ms: float = 0.0
    max_speed_ms: float = 0.0
    split_step_count: int = 0


T_POSITION = CourtPosition(x=T_LINE_X, y=SERVICE_LINE_Y)
T_RADIUS = 1.5  # meters — "at the T" threshold


class MovementAnalyzer:
    """Analyzes player movement patterns relative to the T-position."""

    def compute_metrics(
        self,
        track: PlayerTrack,
        fps: float,
    ) -> MovementMetrics:
        """Compute movement metrics for a player track.

        Args:
            track: Complete player tracking data.
            fps: Video FPS.

        Returns:
            MovementMetrics with all computed values.
        """
        positions = track.court_positions
        if not positions:
            return MovementMetrics()

        # Distance from T
        t_distances = [p.distance_to_t() for p in positions]
        avg_t_dist = sum(t_distances) / len(t_distances)

        # T dominance (% of time within T_RADIUS)
        at_t = sum(1 for d in t_distances if d < T_RADIUS)
        t_dominance = at_t / len(t_distances) * 100

        # Recovery time: average time to return within T_RADIUS after leaving
        recovery_times = self._compute_recovery_times(positions, fps)
        avg_recovery = sum(recovery_times) / len(recovery_times) if recovery_times else 0.0

        # Speed
        speeds = self._compute_speeds(positions, fps)
        avg_speed = sum(speeds) / len(speeds) if speeds else 0.0
        max_speed = max(speeds) if speeds else 0.0

        return MovementMetrics(
            avg_recovery_time_s=avg_recovery,
            avg_distance_from_t=avg_t_dist,
            t_dominance_pct=t_dominance,
            total_distance_m=track.total_distance_m,
            avg_speed_ms=avg_speed,
            max_speed_ms=max_speed,
        )

    def _compute_recovery_times(
        self,
        positions: list[CourtPosition],
        fps: float,
    ) -> list[float]:
        """Compute time to return to T after each excursion."""
        recovery_times: list[float] = []
        left_t_frame: int | None = None

        for i, pos in enumerate(positions):
            dist = pos.distance_to_t()

            if dist >= T_RADIUS and left_t_frame is None:
                left_t_frame = i
            elif dist < T_RADIUS and left_t_frame is not None:
                recovery_frames = i - left_t_frame
                recovery_times.append(recovery_frames / fps)
                left_t_frame = None

        return recovery_times

    def _compute_speeds(
        self,
        positions: list[CourtPosition],
        fps: float,
    ) -> list[float]:
        """Compute per-frame movement speed in m/s."""
        speeds: list[float] = []
        dt = 1.0 / fps

        for i in range(1, len(positions)):
            dist = positions[i].distance_to(positions[i - 1])
            speeds.append(dist / dt)

        return speeds
