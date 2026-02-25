"""Score extraction from broadcast overlays using PaddleOCR.

Detects and reads the scoreboard region in PSA broadcast footage,
extracting current game scores and match state.
"""

from __future__ import annotations

import re

import cv2
import numpy as np

from core.models import Score


class ScoreReader:
    """Reads scores from broadcast video overlays.

    The scoreboard in PSA broadcasts is typically in a fixed position.
    This class crops the scoreboard region, runs OCR, and parses
    the score text using regex patterns.
    """

    def __init__(
        self,
        scoreboard_roi: tuple[int, int, int, int] | None = None,
        lang: str = "en",
    ):
        """
        Args:
            scoreboard_roi: (x1, y1, x2, y2) pixel region of the scoreboard.
                           If None, auto-detection is attempted.
            lang: OCR language.
        """
        self.scoreboard_roi = scoreboard_roi
        self.lang = lang
        self._ocr = None

    def _get_ocr(self):
        """Lazy-load PaddleOCR."""
        if self._ocr is None:
            from paddleocr import PaddleOCR

            self._ocr = PaddleOCR(
                use_angle_cls=False,
                lang=self.lang,
                show_log=False,
                use_gpu=False,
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
            # Default: try top-center region (common for PSA broadcasts)
            h, w = frame.shape[:2]
            crop = frame[0 : int(h * 0.12), int(w * 0.3) : int(w * 0.7)]

        if crop.size == 0:
            return None

        # Preprocess for OCR
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Run OCR
        ocr = self._get_ocr()
        result = ocr.ocr(binary, cls=False)

        if not result or not result[0]:
            return None

        # Extract all text
        texts = []
        for line in result[0]:
            if line and len(line) >= 2:
                text = line[1][0] if isinstance(line[1], (list, tuple)) else str(line[1])
                texts.append(text)

        full_text = " ".join(texts)
        return self._parse_score(full_text)

    def _parse_score(self, text: str) -> Score | None:
        """Parse score text into a Score object.

        Handles common PSA broadcast formats like:
        - "11 - 7"
        - "Player A 5 - 3 Player B"
        - "(2-1) 8-4"
        """
        # Try to find game scores (e.g., "(2-1)")
        games_match = re.search(r"\((\d+)\s*[-–]\s*(\d+)\)", text)
        games_a, games_b = 0, 0
        if games_match:
            games_a = int(games_match.group(1))
            games_b = int(games_match.group(2))

        # Try to find point scores (e.g., "8-4" or "8 - 4")
        score_pattern = re.findall(r"(\d{1,2})\s*[-–]\s*(\d{1,2})", text)
        if not score_pattern:
            return None

        # Take the last score match (usually the current game score)
        last_score = score_pattern[-1]
        player_a = int(last_score[0])
        player_b = int(last_score[1])

        # Validate: scores shouldn't exceed reasonable bounds
        if player_a > 20 or player_b > 20:
            return None

        game_number = games_a + games_b + 1

        return Score(
            player_a=player_a,
            player_b=player_b,
            game_number=game_number,
            games_a=games_a,
            games_b=games_b,
        )
