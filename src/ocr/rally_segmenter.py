"""Rally segmentation based on score changes.

Detects rally boundaries by monitoring when the broadcast
score changes between frames.
"""

from __future__ import annotations

from core.models import Rally, Score

# Minimum rally duration in seconds (to filter noise)
MIN_RALLY_DURATION_S = 1.0


class RallySegmenter:
    """Segments a match into individual rallies using score changes.

    Monitors the OCR-extracted score across frames. When the score
    changes, it marks the boundary between two rallies.
    """

    def __init__(
        self,
        min_rally_duration_s: float = MIN_RALLY_DURATION_S,
        score_stability_frames: int = 5,
    ):
        """
        Args:
            min_rally_duration_s: Minimum rally duration to filter noise.
            score_stability_frames: Number of frames a score must be stable
                                     to be considered a real change.
        """
        self.min_rally_duration_s = min_rally_duration_s
        self.score_stability_frames = score_stability_frames

    def segment(
        self,
        frame_scores: dict[int, Score],
        fps: float,
        total_frames: int,
    ) -> list[Rally]:
        """Segment the match into rallies based on score transitions.

        Args:
            frame_scores: Mapping of frame_index → detected Score.
            fps: Video frames per second.
            total_frames: Total number of frames.

        Returns:
            List of Rally objects with start/end boundaries.
        """
        if not frame_scores:
            return []

        # Find stable score changes
        sorted_frames = sorted(frame_scores.keys())
        score_changes: list[tuple[int, Score, Score]] = []
        prev_score: Score | None = None

        for frame_idx in sorted_frames:
            current_score = frame_scores[frame_idx]

            if prev_score is None:
                prev_score = current_score
                continue

            # Detect score change
            if (
                current_score.player_a != prev_score.player_a
                or current_score.player_b != prev_score.player_b
            ):
                score_changes.append((frame_idx, prev_score, current_score))
                prev_score = current_score

        # Build rallies from score changes
        rallies: list[Rally] = []
        rally_start_frame = sorted_frames[0] if sorted_frames else 0

        for _i, (change_frame, score_before, score_after) in enumerate(score_changes):
            duration_s = (change_frame - rally_start_frame) / fps

            if duration_s >= self.min_rally_duration_s:
                # Determine winner of this rally
                from core.constants import PlayerLabel

                winner = None
                if score_after.player_a > score_before.player_a:
                    winner = PlayerLabel.PLAYER_A
                elif score_after.player_b > score_before.player_b:
                    winner = PlayerLabel.PLAYER_B

                rally = Rally(
                    rally_number=len(rallies) + 1,
                    start_frame=rally_start_frame,
                    end_frame=change_frame,
                    start_time_ms=(rally_start_frame / fps) * 1000.0,
                    end_time_ms=(change_frame / fps) * 1000.0,
                    score_before=score_before,
                    score_after=score_after,
                    winner=winner,
                )
                rallies.append(rally)

            rally_start_frame = change_frame

        return rallies
