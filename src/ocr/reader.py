"""Score extraction from broadcast overlays using PaddleOCR.

Detects and reads the scoreboard region in PSA broadcast footage,
extracting current game scores and match state.
"""

from __future__ import annotations

import os
import re

import cv2
import numpy as np

from core.models import Score


class ScoreReader:
    """Reads scores from PSA broadcast video overlays.

    PSA scoreboard format (bottom center of frame):
        ELIAS  [games_a]  ●  point_a - point_b  [games_b]  COLL

    Where:
        - [games_a], [games_b] are games won by each player (in colored boxes)
        - point_a - point_b is the current game point score (center)
        - ● indicates who is serving (position varies)
    """

    def __init__(
        self,
        scoreboard_roi: tuple[int, int, int, int] | None = None,
        lang: str = "en",
        scale_factor: int = 3,
    ):
        """
        Args:
            scoreboard_roi: (x1, y1, x2, y2) pixel region of the scoreboard.
                           If None, uses default PSA broadcast position (bottom center).
            lang: OCR language.
            scale_factor: Upscale factor for small text (default 3x).
        """
        self.scoreboard_roi = scoreboard_roi
        self.lang = lang
        self.scale_factor = scale_factor
        self._ocr = None

    def _get_ocr(self):
        """Lazy-load PaddleOCR."""
        if self._ocr is None:
            os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
            from paddleocr import PaddleOCR

            self._ocr = PaddleOCR(
                lang=self.lang,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        return self._ocr

    def read_score(self, frame: np.ndarray) -> Score | None:
        """Extract the score from a video frame.

        Args:
            frame: BGR frame from the broadcast.

        Returns:
            Score object if successfully parsed, None otherwise.
        """
        # Crop scoreboard region
        if self.scoreboard_roi:
            x1, y1, x2, y2 = self.scoreboard_roi
            crop = frame[y1:y2, x1:x2]
        else:
            # Default: bottom-center region (standard PSA broadcast position)
            h, w = frame.shape[:2]
            crop = frame[int(h * 0.86) : int(h * 0.91), int(w * 0.21) : int(w * 0.79)]

        if crop.size == 0:
            return None

        # Scale up for better OCR on small text
        if self.scale_factor > 1:
            crop = cv2.resize(
                crop,
                None,
                fx=self.scale_factor,
                fy=self.scale_factor,
                interpolation=cv2.INTER_CUBIC,
            )

        # Run OCR
        ocr = self._get_ocr()
        result = ocr.predict(crop)

        if not result:
            return None

        r = result[0]
        texts = r["rec_texts"]
        scores = r["rec_scores"]

        if not texts:
            return None

        return self._parse_psa_scoreboard(texts, scores)

    def _parse_psa_scoreboard(self, texts: list[str], confidences: list[float]) -> Score | None:
        """Parse PSA broadcast scoreboard OCR output.

        Expected 5 text elements (high confidence):
            [NAME_A, GAMES_A, "POINT_A - POINT_B", GAMES_B, NAME_B]

        The center element contains the current game point score with a dash.
        """
        if len(texts) < 3:
            return None

        # Find the center element containing the point score (has a dash)
        center_idx = None
        for i, text in enumerate(texts):
            if re.search(r"\d+\s*[-–]\s*\d+", text):
                center_idx = i
                break

        if center_idx is None:
            return None

        # Extract point scores from center element
        match = re.search(r"(\d+)\s*[-–]\s*(\d+)", texts[center_idx])
        if not match:
            return None

        point_a = int(match.group(1))
        point_b = int(match.group(2))

        # Validate: point scores shouldn't exceed reasonable bounds
        if point_a > 20 or point_b > 20:
            return None

        # Extract games won from elements adjacent to center
        games_a = 0
        games_b = 0

        # Games for player A: look for a digit before the center element
        for i in range(center_idx - 1, -1, -1):
            digit_match = re.match(r"^(\d+)$", texts[i].strip())
            if digit_match:
                games_a = int(digit_match.group(1))
                break

        # Games for player B: look for a digit after the center element
        for i in range(center_idx + 1, len(texts)):
            digit_match = re.match(r"^(\d+)$", texts[i].strip())
            if digit_match:
                games_b = int(digit_match.group(1))
                break

        game_number = games_a + games_b + 1

        return Score(
            player_a=point_a,
            player_b=point_b,
            game_number=game_number,
            games_a=games_a,
            games_b=games_b,
        )
