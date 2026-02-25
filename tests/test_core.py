"""Tests for core data models and constants."""

from core.constants import (
    COURT_LENGTH,
    COURT_REFERENCE_POINTS,
    COURT_WIDTH,
    SERVICE_LINE_Y,
    T_LINE_X,
    CourtZone,
    PlayerLabel,
)
from core.models import BoundingBox, CourtPosition, PlayerTrack, Score


def test_court_dimensions():
    assert COURT_WIDTH == 6.4
    assert COURT_LENGTH == 9.75


def test_court_reference_points():
    assert COURT_REFERENCE_POINTS["front_left"] == (0.0, 0.0)
    assert COURT_REFERENCE_POINTS["front_right"] == (6.4, 0.0)
    assert COURT_REFERENCE_POINTS["back_right"] == (6.4, 9.75)
    assert COURT_REFERENCE_POINTS["t_position"] == (T_LINE_X, SERVICE_LINE_Y)


def test_court_zone_t_position():
    zone = CourtZone.from_position(T_LINE_X, SERVICE_LINE_Y)
    assert zone == CourtZone.T_ZONE


def test_court_zone_front_left():
    zone = CourtZone.from_position(0.5, 0.5)
    assert zone == CourtZone.FRONT_LEFT


def test_court_zone_back_right():
    zone = CourtZone.from_position(5.5, 9.0)
    assert zone == CourtZone.BACK_RIGHT


def test_bounding_box_properties():
    bbox = BoundingBox(x1=100, y1=200, x2=200, y2=400)
    assert bbox.center == (150, 300)
    assert bbox.bottom_center == (150, 400)
    assert bbox.width == 100
    assert bbox.height == 200
    assert bbox.area == 20000


def test_court_position_distance():
    p1 = CourtPosition(x=0.0, y=0.0)
    p2 = CourtPosition(x=3.0, y=4.0)
    assert abs(p1.distance_to(p2) - 5.0) < 0.001


def test_court_position_distance_to_t():
    t_pos = CourtPosition(x=T_LINE_X, y=SERVICE_LINE_Y)
    assert abs(t_pos.distance_to_t()) < 0.001


def test_court_position_zone():
    pos = CourtPosition(x=T_LINE_X, y=SERVICE_LINE_Y)
    assert pos.zone == CourtZone.T_ZONE


def test_score_model():
    score = Score(player_a=5, player_b=3, game_number=2, games_a=1, games_b=0)
    assert score.player_a == 5
    assert score.player_b == 3
    assert score.game_number == 2


def test_player_track_empty():
    track = PlayerTrack(track_id=1, label=PlayerLabel.PLAYER_A)
    assert track.total_distance_m == 0.0
    assert track.avg_speed_ms == 0.0
    assert track.t_dominance_ratio() == 0.0


def test_player_track_distance():
    track = PlayerTrack(
        track_id=1,
        label=PlayerLabel.PLAYER_A,
        court_positions=[
            CourtPosition(x=0.0, y=0.0),
            CourtPosition(x=3.0, y=4.0),
            CourtPosition(x=6.0, y=8.0),
        ],
    )
    # Distance: 5.0 + 5.0 = 10.0
    assert abs(track.total_distance_m - 10.0) < 0.01
