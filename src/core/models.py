"""Pydantic data models for squash vision analytics.

These models define the data structures passed between pipeline stages.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from core.constants import CourtZone, PlayerLabel

# --- Detection Models ---


class BoundingBox(BaseModel):
    """Bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Bottom center — approximates foot position for court mapping."""
        return ((self.x1 + self.x2) / 2, self.y2)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height


class CourtPosition(BaseModel):
    """Position on the court in real-world meters."""

    x: float = Field(description="X coordinate (0=left wall, 6.4=right wall)")
    y: float = Field(description="Y coordinate (0=front wall, 9.75=back wall)")

    @property
    def zone(self) -> CourtZone:
        return CourtZone.from_position(self.x, self.y)

    def distance_to(self, other: CourtPosition) -> float:
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** 0.5

    def distance_to_t(self) -> float:
        from core.constants import SERVICE_LINE_Y, T_LINE_X

        return ((self.x - T_LINE_X) ** 2 + (self.y - SERVICE_LINE_Y) ** 2) ** 0.5


class PlayerDetection(BaseModel):
    """Single player detection in one frame."""

    frame_idx: int
    timestamp_ms: float
    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    label: PlayerLabel | None = None


class PlayerTrack(BaseModel):
    """Tracked player across multiple frames."""

    track_id: int
    label: PlayerLabel
    detections: list[PlayerDetection] = Field(default_factory=list)
    court_positions: list[CourtPosition] = Field(default_factory=list)

    @property
    def total_distance_m(self) -> float:
        """Total distance covered in meters."""
        if len(self.court_positions) < 2:
            return 0.0
        total = 0.0
        for i in range(1, len(self.court_positions)):
            total += self.court_positions[i].distance_to(self.court_positions[i - 1])
        return total

    @property
    def avg_speed_ms(self) -> float:
        """Average speed in m/s based on detections timestamps."""
        if len(self.detections) < 2:
            return 0.0
        duration_s = (self.detections[-1].timestamp_ms - self.detections[0].timestamp_ms) / 1000.0
        if duration_s <= 0:
            return 0.0
        return self.total_distance_m / duration_s

    def t_dominance_ratio(self) -> float:
        """Fraction of time spent within 1.5m of the T-position."""
        if not self.court_positions:
            return 0.0
        near_t = sum(1 for p in self.court_positions if p.distance_to_t() < 1.5)
        return near_t / len(self.court_positions)


class BallDetection(BaseModel):
    """Single ball detection in one frame."""

    frame_idx: int
    timestamp_ms: float
    x: float = Field(description="X pixel coordinate of ball center")
    y: float = Field(description="Y pixel coordinate of ball center")
    confidence: float = Field(ge=0.0, le=1.0)
    visible: bool = True
    interpolated: bool = False


class BallTrajectory(BaseModel):
    """Ball trajectory across a rally or segment."""

    detections: list[BallDetection] = Field(default_factory=list)
    court_positions: list[CourtPosition] = Field(default_factory=list)

    @property
    def bounce_positions(self) -> list[CourtPosition]:
        """Positions where the ball bounced on the floor.

        Detected by finding local minima in the y-pixel coordinate
        (ball moving downward then upward = floor bounce).
        Populated by the trajectory analyzer, not computed here.
        """
        # This will be populated by the ball trajectory analyzer
        return []

    def avg_speed_kmh(self, fps: float) -> float:
        """Average ball speed in km/h."""
        if len(self.court_positions) < 2 or fps <= 0:
            return 0.0
        total_dist = 0.0
        for i in range(1, len(self.court_positions)):
            total_dist += self.court_positions[i].distance_to(self.court_positions[i - 1])
        duration_s = (len(self.court_positions) - 1) / fps
        speed_ms = total_dist / duration_s
        return speed_ms * 3.6


# --- Match Structure ---


class Score(BaseModel):
    """Game score at a point in time."""

    player_a: int = 0
    player_b: int = 0
    game_number: int = 1
    games_a: int = 0
    games_b: int = 0


class Rally(BaseModel):
    """A single rally within a game."""

    rally_number: int
    start_frame: int
    end_frame: int
    start_time_ms: float
    end_time_ms: float
    score_before: Score
    score_after: Score
    player_tracks: dict[str, PlayerTrack] = Field(default_factory=dict)
    ball_trajectory: BallTrajectory | None = None
    winner: PlayerLabel | None = None

    @property
    def duration_s(self) -> float:
        return (self.end_time_ms - self.start_time_ms) / 1000.0

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame


class Game(BaseModel):
    """A single game within a match."""

    game_number: int
    rallies: list[Rally] = Field(default_factory=list)
    winner: PlayerLabel | None = None
    final_score_a: int = 0
    final_score_b: int = 0

    @property
    def rally_count(self) -> int:
        return len(self.rallies)

    @property
    def avg_rally_duration_s(self) -> float:
        if not self.rallies:
            return 0.0
        return sum(r.duration_s for r in self.rallies) / len(self.rallies)


class MatchResult(BaseModel):
    """Complete match analysis result."""

    match_id: str
    video_path: str
    fps: float
    frame_count: int
    duration_s: float
    player_a_name: str = "Player A"
    player_b_name: str = "Player B"
    games: list[Game] = Field(default_factory=list)

    @property
    def total_rallies(self) -> int:
        return sum(g.rally_count for g in self.games)

    @property
    def winner(self) -> PlayerLabel | None:
        wins_a = sum(1 for g in self.games if g.winner == PlayerLabel.PLAYER_A)
        wins_b = sum(1 for g in self.games if g.winner == PlayerLabel.PLAYER_B)
        if wins_a >= 3:
            return PlayerLabel.PLAYER_A
        if wins_b >= 3:
            return PlayerLabel.PLAYER_B
        return None


# --- Pipeline Config ---


class CalibrationData(BaseModel):
    """Court calibration data from manual corner annotation."""

    pixel_points: list[tuple[float, float]] = Field(
        description="Court corner/reference points in pixel coordinates"
    )
    court_points: list[tuple[float, float]] = Field(
        description="Corresponding real-world court coordinates in meters"
    )
    image_width: int
    image_height: int


class PipelineConfig(BaseModel):
    """Configuration for the video processing pipeline."""

    # Input
    video_path: str
    calibration: CalibrationData | None = None
    start_time_s: float = 0.0
    duration_s: float | None = None  # None = process entire video

    # Detection
    detector_model: str = "yolo11m.pt"
    detector_confidence: float = 0.20

    # Tracking (supervision ByteTrack)
    lost_track_buffer: int = 250  # frames to keep lost tracks (5s at 50fps)
    minimum_consecutive_frames: int = 3

    # Court region filter (pixel coords, None = auto from frame size)
    court_region: dict[str, int] | None = None

    # Ball tracking
    ball_model: str = "tracknet_squash.pt"
    ball_confidence: float = 0.3
    enable_ball_tracking: bool = False  # disabled by default until model is trained

    # OCR
    enable_ocr: bool = True
    ocr_sample_interval: int = 50  # run OCR every N frames (1s at 50fps)
    scoreboard_roi: tuple[int, int, int, int] | None = None  # x1, y1, x2, y2

    # Output
    output_dir: str = "output"
    save_annotated_video: bool = True
    save_analytics: bool = True
    save_positions: bool = True  # save per-player position .npy files
    save_heatmaps: bool = True
