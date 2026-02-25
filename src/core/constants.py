"""Squash court dimensions and game constants.

All measurements in meters per World Squash Federation specifications.
Origin (0, 0) is the front-left corner of the court (viewed from above).
X-axis runs left-to-right (width), Y-axis runs front-to-back (length).
"""

from enum import StrEnum

# --- Court dimensions (meters) ---
COURT_WIDTH: float = 6.4
COURT_LENGTH: float = 9.75

# Aliases for clarity in different contexts
COURT_HEIGHT = COURT_LENGTH  # when viewed top-down, "height" = length

# Service boxes
SERVICE_BOX_SIZE: float = 1.6  # square service boxes
SERVICE_LINE_Y: float = 5.44  # distance from front wall to service line (short line)

# T-line
T_LINE_Y: float = SERVICE_LINE_Y  # same as short line
T_LINE_X: float = COURT_WIDTH / 2  # center of court = 3.2m

# Half court line runs from short line to back wall along center
HALF_COURT_X: float = COURT_WIDTH / 2

# Front wall lines (heights, for reference)
TIN_HEIGHT: float = 0.43  # bottom of front wall
SERVICE_LINE_HEIGHT: float = 1.78  # service line on front wall
FRONT_WALL_OUT_HEIGHT: float = 4.57  # out line on front wall

# Side wall out line descends from front to back
SIDE_WALL_FRONT_HEIGHT: float = 4.57  # meets front wall out line
SIDE_WALL_BACK_HEIGHT: float = 2.13  # at back wall

# Back wall out line
BACK_WALL_OUT_HEIGHT: float = 2.13

# Ball specifications
BALL_DIAMETER: float = 0.040  # 40mm
BALL_MAX_SPEED_KMH: float = 267.0  # world record

# --- Court reference points for calibration ---
# These are the key points you'd click during manual calibration.
# Coordinates are in meters from the front-left corner (0, 0).
COURT_REFERENCE_POINTS: dict[str, tuple[float, float]] = {
    # Corners
    "front_left": (0.0, 0.0),
    "front_right": (COURT_WIDTH, 0.0),
    "back_left": (0.0, COURT_LENGTH),
    "back_right": (COURT_WIDTH, COURT_LENGTH),
    # T-position
    "t_position": (T_LINE_X, T_LINE_Y),
    # Short line / service line endpoints
    "short_line_left": (0.0, SERVICE_LINE_Y),
    "short_line_right": (COURT_WIDTH, SERVICE_LINE_Y),
    # Service box corners (left box)
    "service_box_left_inner": (SERVICE_BOX_SIZE, SERVICE_LINE_Y),
    "service_box_left_back": (0.0, SERVICE_LINE_Y + SERVICE_BOX_SIZE),
    "service_box_left_corner": (SERVICE_BOX_SIZE, SERVICE_LINE_Y + SERVICE_BOX_SIZE),
    # Service box corners (right box)
    "service_box_right_inner": (COURT_WIDTH - SERVICE_BOX_SIZE, SERVICE_LINE_Y),
    "service_box_right_back": (COURT_WIDTH, SERVICE_LINE_Y + SERVICE_BOX_SIZE),
    "service_box_right_corner": (
        COURT_WIDTH - SERVICE_BOX_SIZE,
        SERVICE_LINE_Y + SERVICE_BOX_SIZE,
    ),
    # Half court line endpoints
    "half_court_front": (HALF_COURT_X, SERVICE_LINE_Y),
    "half_court_back": (HALF_COURT_X, COURT_LENGTH),
}


class CourtZone(StrEnum):
    """Named zones on the squash court for analytics."""

    FRONT_LEFT = "front_left"
    FRONT_RIGHT = "front_right"
    FRONT_CENTER = "front_center"
    MID_LEFT = "mid_left"
    MID_RIGHT = "mid_right"
    T_ZONE = "t_zone"
    BACK_LEFT = "back_left"
    BACK_RIGHT = "back_right"
    BACK_CENTER = "back_center"

    @staticmethod
    def from_position(x: float, y: float) -> "CourtZone":
        """Determine which court zone a position falls in.

        Args:
            x: X coordinate in meters (0 = left wall, 6.4 = right wall)
            y: Y coordinate in meters (0 = front wall, 9.75 = back wall)
        """
        # Thirds along width
        third_w = COURT_WIDTH / 3
        # Thirds along length
        third_l = COURT_LENGTH / 3

        # T-zone: circular area around T-position (radius ~1.5m)
        t_dist = ((x - T_LINE_X) ** 2 + (y - T_LINE_Y) ** 2) ** 0.5
        if t_dist < 1.5:
            return CourtZone.T_ZONE

        if y < third_l:
            # Front third
            if x < third_w:
                return CourtZone.FRONT_LEFT
            elif x > 2 * third_w:
                return CourtZone.FRONT_RIGHT
            else:
                return CourtZone.FRONT_CENTER
        elif y < 2 * third_l:
            # Mid third
            if x < COURT_WIDTH / 2:
                return CourtZone.MID_LEFT
            else:
                return CourtZone.MID_RIGHT
        else:
            # Back third
            if x < third_w:
                return CourtZone.BACK_LEFT
            elif x > 2 * third_w:
                return CourtZone.BACK_RIGHT
            else:
                return CourtZone.BACK_CENTER


class PlayerLabel(StrEnum):
    """Player identification labels."""

    PLAYER_A = "player_a"
    PLAYER_B = "player_b"


# Scoring
POINTS_TO_WIN_GAME: int = 11
GAMES_TO_WIN_MATCH: int = 3  # best of 5
