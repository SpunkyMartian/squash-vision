"""Match statistics calculation.

Computes analytics including T-position dominance, distance covered,
rally length distribution, and court zone usage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.constants import PlayerLabel
from core.models import PlayerTrack, Rally


@dataclass
class PlayerStats:
    """Aggregated statistics for a single player."""

    label: PlayerLabel
    total_distance_m: float = 0.0
    avg_speed_ms: float = 0.0
    max_speed_ms: float = 0.0
    t_dominance_ratio: float = 0.0
    zone_distribution: dict[str, float] = field(default_factory=dict)
    rallies_won: int = 0
    rallies_lost: int = 0

    @property
    def win_percentage(self) -> float:
        total = self.rallies_won + self.rallies_lost
        return (self.rallies_won / total * 100) if total > 0 else 0.0


@dataclass
class RallyStats:
    """Statistics for rally length distribution."""

    count: int = 0
    avg_duration_s: float = 0.0
    median_duration_s: float = 0.0
    min_duration_s: float = 0.0
    max_duration_s: float = 0.0
    duration_distribution: list[float] = field(default_factory=list)


class MatchStatsCalculator:
    """Calculates comprehensive match statistics."""

    def compute_player_stats(
        self,
        track: PlayerTrack,
        rallies: list[Rally],
    ) -> PlayerStats:
        """Compute stats for a single player across all rallies.

        Args:
            track: Player's complete track data.
            rallies: All rallies in the match.

        Returns:
            Aggregated PlayerStats.
        """
        stats = PlayerStats(label=track.label)
        stats.total_distance_m = track.total_distance_m
        stats.avg_speed_ms = track.avg_speed_ms
        stats.t_dominance_ratio = track.t_dominance_ratio()

        # Zone distribution
        zone_counts: dict[str, int] = {}
        for pos in track.court_positions:
            zone = pos.zone.value
            zone_counts[zone] = zone_counts.get(zone, 0) + 1

        total_positions = len(track.court_positions)
        if total_positions > 0:
            stats.zone_distribution = {
                zone: count / total_positions for zone, count in zone_counts.items()
            }

        # Rally win/loss
        for rally in rallies:
            if rally.winner == track.label:
                stats.rallies_won += 1
            elif rally.winner is not None:
                stats.rallies_lost += 1

        return stats

    def compute_rally_stats(self, rallies: list[Rally]) -> RallyStats:
        """Compute rally length distribution statistics.

        Args:
            rallies: List of rallies.

        Returns:
            RallyStats with distribution data.
        """
        if not rallies:
            return RallyStats()

        durations = [r.duration_s for r in rallies]

        return RallyStats(
            count=len(rallies),
            avg_duration_s=float(np.mean(durations)),
            median_duration_s=float(np.median(durations)),
            min_duration_s=float(np.min(durations)),
            max_duration_s=float(np.max(durations)),
            duration_distribution=durations,
        )

    def compute_zone_matchup(
        self,
        rallies: list[Rally],
        player_label: PlayerLabel,
    ) -> dict[str, float]:
        """Compute win percentage by court zone.

        Shows how often a player wins rallies when the winning shot
        is played from each zone.

        Args:
            rallies: List of rallies with player tracks and court positions.
            player_label: Which player to analyze.

        Returns:
            Mapping of zone name → win percentage.
        """
        zone_wins: dict[str, int] = {}
        zone_total: dict[str, int] = {}

        for rally in rallies:
            # Get the player's last position in this rally
            track = rally.player_tracks.get(player_label.value)
            if not track or not track.court_positions:
                continue

            last_pos = track.court_positions[-1]
            zone = last_pos.zone.value

            zone_total[zone] = zone_total.get(zone, 0) + 1
            if rally.winner == player_label:
                zone_wins[zone] = zone_wins.get(zone, 0) + 1

        result: dict[str, float] = {}
        for zone in zone_total:
            wins = zone_wins.get(zone, 0)
            result[zone] = wins / zone_total[zone] * 100 if zone_total[zone] > 0 else 0.0

        return result
