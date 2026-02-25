"""Homography mapping between pixel and court coordinates.

Computes a perspective transform from manually annotated court corners
in the video frame to real-world squash court coordinates (meters).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from core.constants import COURT_LENGTH, COURT_REFERENCE_POINTS, COURT_WIDTH
from core.models import CalibrationData, CourtPosition


class HomographyMapper:
    """Maps between pixel coordinates and court coordinates using homography.

    The homography matrix H transforms points from the video frame (pixels)
    to the court plane (meters), and H_inv does the reverse.
    """

    def __init__(self, calibration: CalibrationData):
        self.calibration = calibration
        self.H, self.H_inv = self._compute_homography()

    def _compute_homography(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute the homography matrix from calibration data."""
        src = np.array(self.calibration.pixel_points, dtype=np.float32)
        dst = np.array(self.calibration.court_points, dtype=np.float32)

        if len(src) == 4:
            h_matrix = cv2.getPerspectiveTransform(src, dst)
        else:
            h_matrix, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

        h_inv = np.linalg.inv(h_matrix)
        return h_matrix, h_inv

    def pixel_to_court(self, px: float, py: float) -> CourtPosition:
        """Transform a pixel coordinate to court position in meters.

        Args:
            px: X pixel coordinate in the video frame.
            py: Y pixel coordinate in the video frame.

        Returns:
            CourtPosition with x, y in meters.
        """
        point = np.array([[[px, py]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(point, self.H)
        x, y = float(transformed[0, 0, 0]), float(transformed[0, 0, 1])

        # Clamp to court bounds
        x = max(0.0, min(x, COURT_WIDTH))
        y = max(0.0, min(y, COURT_LENGTH))

        return CourtPosition(x=x, y=y)

    def court_to_pixel(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Transform a court position (meters) to pixel coordinates.

        Args:
            x_m: X coordinate in meters.
            y_m: Y coordinate in meters.

        Returns:
            (px, py) pixel coordinates in the video frame.
        """
        point = np.array([[[x_m, y_m]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(point, self.H_inv)
        return float(transformed[0, 0, 0]), float(transformed[0, 0, 1])

    def save(self, path: str | Path) -> None:
        """Save calibration data to a JSON file."""
        path = Path(path)
        data = self.calibration.model_dump()
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> HomographyMapper:
        """Load calibration data from a JSON file."""
        path = Path(path)
        data = json.loads(path.read_text())
        calibration = CalibrationData(**data)
        return cls(calibration)

    @classmethod
    def from_corners(
        cls,
        pixel_corners: list[tuple[float, float]],
        image_width: int,
        image_height: int,
    ) -> HomographyMapper:
        """Create a mapper from 4 court corner pixel coordinates.

        Corners should be provided in order:
        front-left, front-right, back-right, back-left.

        Args:
            pixel_corners: 4 corner points in pixel coordinates.
            image_width: Video frame width.
            image_height: Video frame height.

        Returns:
            Configured HomographyMapper.
        """
        if len(pixel_corners) != 4:
            raise ValueError(f"Expected 4 corners, got {len(pixel_corners)}")

        court_corners = [
            COURT_REFERENCE_POINTS["front_left"],
            COURT_REFERENCE_POINTS["front_right"],
            COURT_REFERENCE_POINTS["back_right"],
            COURT_REFERENCE_POINTS["back_left"],
        ]

        calibration = CalibrationData(
            pixel_points=pixel_corners,
            court_points=court_corners,
            image_width=image_width,
            image_height=image_height,
        )

        return cls(calibration)
