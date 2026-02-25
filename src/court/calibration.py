"""Court calibration UI for manual corner annotation.

Provides an OpenCV-based interactive UI where the user clicks on
court corners/reference points in a video frame to establish
the pixel-to-court coordinate mapping.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.constants import COURT_REFERENCE_POINTS
from court.homography import HomographyMapper


class CourtCalibrator:
    """Interactive court calibration via corner clicking.

    Usage:
        calibrator = CourtCalibrator()
        mapper = calibrator.calibrate_from_frame(frame)
        mapper.save("calibration.json")
    """

    POINT_ORDER = [
        ("front_left", "Front-Left corner"),
        ("front_right", "Front-Right corner"),
        ("back_right", "Back-Right corner"),
        ("back_left", "Back-Left corner"),
    ]

    EXTENDED_POINTS = [
        ("short_line_left", "Short line left endpoint"),
        ("short_line_right", "Short line right endpoint"),
        ("t_position", "T-position (center)"),
        ("half_court_back", "Half court line at back wall"),
    ]

    def __init__(self, use_extended: bool = False):
        """
        Args:
            use_extended: If True, prompt for 8 points instead of 4
                          for higher accuracy calibration.
        """
        self.use_extended = use_extended
        self._clicked_points: list[tuple[float, float]] = []
        self._current_point_idx = 0

    def calibrate_from_frame(self, frame: np.ndarray) -> HomographyMapper:
        """Open an interactive window to calibrate court corners.

        Args:
            frame: A video frame (BGR numpy array) showing the court.

        Returns:
            Configured HomographyMapper.
        """
        points_to_collect = list(self.POINT_ORDER)
        if self.use_extended:
            points_to_collect.extend(self.EXTENDED_POINTS)

        self._clicked_points = []
        self._current_point_idx = 0
        display = frame.copy()

        window_name = "Court Calibration - Click corners (ESC to cancel)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

        def on_click(event: int, x: int, y: int, flags: int, param: object) -> None:
            if event == cv2.EVENT_LBUTTONDOWN and self._current_point_idx < len(points_to_collect):
                    self._clicked_points.append((float(x), float(y)))

                    # Draw the clicked point
                    cv2.circle(display, (x, y), 6, (0, 255, 0), -1)
                    cv2.circle(display, (x, y), 8, (0, 255, 0), 2)
                    label = points_to_collect[self._current_point_idx][0]
                    cv2.putText(
                        display,
                        label,
                        (x + 10, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                    )

                    self._current_point_idx += 1

        cv2.setMouseCallback(window_name, on_click)

        while self._current_point_idx < len(points_to_collect):
            # Show instruction
            info_display = display.copy()
            point_name = points_to_collect[self._current_point_idx][1]
            msg = f"Click: {point_name} ({self._current_point_idx + 1}/{len(points_to_collect)})"
            cv2.putText(
                info_display,
                msg,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 200, 255),
                2,
            )
            cv2.imshow(window_name, info_display)

            key = cv2.waitKey(50) & 0xFF
            if key == 27:  # ESC
                cv2.destroyWindow(window_name)
                raise KeyboardInterrupt("Calibration cancelled by user")

        cv2.destroyWindow(window_name)

        # Build court coordinate list matching clicked points
        court_points = [
            COURT_REFERENCE_POINTS[p[0]] for p in points_to_collect
        ]

        h, w = frame.shape[:2]

        if not self.use_extended:
            return HomographyMapper.from_corners(self._clicked_points, w, h)

        from core.models import CalibrationData

        calibration = CalibrationData(
            pixel_points=self._clicked_points,
            court_points=court_points,
            image_width=w,
            image_height=h,
        )
        return HomographyMapper(calibration)

    def calibrate_from_video(
        self,
        video_path: str | Path,
        frame_index: int = 0,
    ) -> HomographyMapper:
        """Extract a frame from a video and calibrate.

        Args:
            video_path: Path to the video file.
            frame_index: Which frame to use for calibration.

        Returns:
            Configured HomographyMapper.
        """
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            raise ValueError(f"Could not read frame {frame_index} from {video_path}")

        return self.calibrate_from_frame(frame)
