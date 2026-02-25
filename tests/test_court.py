"""Tests for court calibration and homography."""


from core.models import CalibrationData
from court.homography import HomographyMapper


def test_identity_homography():
    """Test that identity-like mapping works."""
    # Create a simple mapping where pixel coords match court coords
    # (scaled by 100)
    calibration = CalibrationData(
        pixel_points=[
            (0.0, 0.0),
            (640.0, 0.0),
            (640.0, 975.0),
            (0.0, 975.0),
        ],
        court_points=[
            (0.0, 0.0),
            (6.4, 0.0),
            (6.4, 9.75),
            (0.0, 9.75),
        ],
        image_width=640,
        image_height=975,
    )

    mapper = HomographyMapper(calibration)

    # Test corner mapping
    pos = mapper.pixel_to_court(0.0, 0.0)
    assert abs(pos.x - 0.0) < 0.1
    assert abs(pos.y - 0.0) < 0.1

    pos = mapper.pixel_to_court(640.0, 975.0)
    assert abs(pos.x - 6.4) < 0.1
    assert abs(pos.y - 9.75) < 0.1

    # Test center mapping
    pos = mapper.pixel_to_court(320.0, 487.5)
    assert abs(pos.x - 3.2) < 0.1
    assert abs(pos.y - 4.875) < 0.1


def test_from_corners():
    """Test creating mapper from 4 corner pixels."""
    mapper = HomographyMapper.from_corners(
        pixel_corners=[
            (100, 50),
            (500, 50),
            (500, 700),
            (100, 700),
        ],
        image_width=640,
        image_height=720,
    )

    # Corners should map correctly
    pos = mapper.pixel_to_court(100, 50)
    assert abs(pos.x - 0.0) < 0.2
    assert abs(pos.y - 0.0) < 0.2


def test_round_trip():
    """Test pixel → court → pixel round trip."""
    calibration = CalibrationData(
        pixel_points=[
            (0.0, 0.0),
            (640.0, 0.0),
            (640.0, 975.0),
            (0.0, 975.0),
        ],
        court_points=[
            (0.0, 0.0),
            (6.4, 0.0),
            (6.4, 9.75),
            (0.0, 9.75),
        ],
        image_width=640,
        image_height=975,
    )

    mapper = HomographyMapper(calibration)

    # Round trip a point
    test_px, test_py = 300.0, 500.0
    court_pos = mapper.pixel_to_court(test_px, test_py)
    px_back, py_back = mapper.court_to_pixel(court_pos.x, court_pos.y)

    assert abs(px_back - test_px) < 1.0
    assert abs(py_back - test_py) < 1.0
