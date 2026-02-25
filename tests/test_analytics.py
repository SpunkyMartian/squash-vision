"""Tests for analytics and heat map generation."""


from analytics.stats import MatchStatsCalculator
from core.constants import PlayerLabel
from core.models import CourtPosition, PlayerTrack, Rally, Score


def test_rally_stats_empty():
    calc = MatchStatsCalculator()
    stats = calc.compute_rally_stats([])
    assert stats.count == 0
    assert stats.avg_duration_s == 0.0


def test_rally_stats_basic():
    rallies = [
        Rally(
            rally_number=1,
            start_frame=0,
            end_frame=300,
            start_time_ms=0,
            end_time_ms=10000,
            score_before=Score(),
            score_after=Score(player_a=1),
        ),
        Rally(
            rally_number=2,
            start_frame=300,
            end_frame=900,
            start_time_ms=10000,
            end_time_ms=30000,
            score_before=Score(player_a=1),
            score_after=Score(player_a=1, player_b=1),
        ),
    ]

    calc = MatchStatsCalculator()
    stats = calc.compute_rally_stats(rallies)

    assert stats.count == 2
    assert abs(stats.avg_duration_s - 15.0) < 0.1
    assert abs(stats.min_duration_s - 10.0) < 0.1
    assert abs(stats.max_duration_s - 20.0) < 0.1


def test_player_stats():
    track = PlayerTrack(
        track_id=1,
        label=PlayerLabel.PLAYER_A,
        court_positions=[
            CourtPosition(x=3.2, y=5.44),  # at T
            CourtPosition(x=3.2, y=5.44),  # at T
            CourtPosition(x=1.0, y=2.0),   # front left
            CourtPosition(x=5.0, y=8.0),   # back right
        ],
    )

    rallies = [
        Rally(
            rally_number=1,
            start_frame=0,
            end_frame=100,
            start_time_ms=0,
            end_time_ms=3333,
            score_before=Score(),
            score_after=Score(player_a=1),
            winner=PlayerLabel.PLAYER_A,
        ),
        Rally(
            rally_number=2,
            start_frame=100,
            end_frame=200,
            start_time_ms=3333,
            end_time_ms=6666,
            score_before=Score(player_a=1),
            score_after=Score(player_a=1, player_b=1),
            winner=PlayerLabel.PLAYER_B,
        ),
    ]

    calc = MatchStatsCalculator()
    stats = calc.compute_player_stats(track, rallies)

    assert stats.label == PlayerLabel.PLAYER_A
    assert stats.rallies_won == 1
    assert stats.rallies_lost == 1
    assert stats.win_percentage == 50.0
    assert stats.total_distance_m > 0
    assert stats.t_dominance_ratio > 0  # some time at T
