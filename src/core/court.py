"""Squash court template rendering for 2D top-down view.

Renders a regulation squash court as a 2D image with proper proportions
for use in heat maps, player position overlays, and tactical analysis.
"""

from __future__ import annotations

import numpy as np

from core.constants import (
    COURT_LENGTH,
    COURT_REFERENCE_POINTS,
    COURT_WIDTH,
    HALF_COURT_X,
    SERVICE_BOX_SIZE,
    SERVICE_LINE_Y,
)

# Default rendering scale: pixels per meter
DEFAULT_SCALE = 80  # 80 px/m → court image is ~512 x 780 pixels


def render_court(
    scale: int = DEFAULT_SCALE,
    line_color: tuple[int, int, int] = (255, 255, 255),
    bg_color: tuple[int, int, int] = (40, 44, 52),
    line_thickness: int = 2,
    show_labels: bool = False,
    show_t: bool = True,
) -> np.ndarray:
    """Render a 2D top-down squash court image.

    Args:
        scale: Pixels per meter.
        line_color: RGB color for court lines.
        bg_color: RGB background color.
        line_thickness: Line width in pixels.
        show_labels: Whether to draw zone labels.
        show_t: Whether to draw the T-position marker.

    Returns:
        NumPy array (H, W, 3) BGR image of the court.
    """
    import cv2

    padding = int(1.0 * scale)  # 1m padding around court
    img_w = int(COURT_WIDTH * scale) + 2 * padding
    img_h = int(COURT_LENGTH * scale) + 2 * padding

    img = np.full((img_h, img_w, 3), bg_color, dtype=np.uint8)

    def m2px(x_m: float, y_m: float) -> tuple[int, int]:
        """Convert meters to pixel coordinates."""
        px = int(x_m * scale) + padding
        py = int(y_m * scale) + padding
        return (px, py)

    # Court outline
    cv2.rectangle(
        img,
        m2px(0, 0),
        m2px(COURT_WIDTH, COURT_LENGTH),
        line_color,
        line_thickness,
    )

    # Short line (service line) — horizontal across full width
    cv2.line(
        img,
        m2px(0, SERVICE_LINE_Y),
        m2px(COURT_WIDTH, SERVICE_LINE_Y),
        line_color,
        line_thickness,
    )

    # Half court line — vertical from short line to back wall
    cv2.line(
        img,
        m2px(HALF_COURT_X, SERVICE_LINE_Y),
        m2px(HALF_COURT_X, COURT_LENGTH),
        line_color,
        line_thickness,
    )

    # Left service box
    cv2.rectangle(
        img,
        m2px(0, SERVICE_LINE_Y),
        m2px(SERVICE_BOX_SIZE, SERVICE_LINE_Y + SERVICE_BOX_SIZE),
        line_color,
        line_thickness,
    )

    # Right service box
    cv2.rectangle(
        img,
        m2px(COURT_WIDTH - SERVICE_BOX_SIZE, SERVICE_LINE_Y),
        m2px(COURT_WIDTH, SERVICE_LINE_Y + SERVICE_BOX_SIZE),
        line_color,
        line_thickness,
    )

    # T-position marker
    if show_t:
        t_px = m2px(HALF_COURT_X, SERVICE_LINE_Y)
        cv2.drawMarker(
            img,
            t_px,
            color=(0, 200, 255),  # yellow-orange
            markerType=cv2.MARKER_CROSS,
            markerSize=int(0.3 * scale),
            thickness=line_thickness + 1,
        )

    # Zone labels
    if show_labels:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.4 * scale / DEFAULT_SCALE
        zones = {
            "FRONT L": (COURT_WIDTH * 0.17, COURT_LENGTH * 0.15),
            "FRONT R": (COURT_WIDTH * 0.73, COURT_LENGTH * 0.15),
            "MID L": (COURT_WIDTH * 0.17, COURT_LENGTH * 0.48),
            "MID R": (COURT_WIDTH * 0.73, COURT_LENGTH * 0.48),
            "BACK L": (COURT_WIDTH * 0.17, COURT_LENGTH * 0.82),
            "BACK R": (COURT_WIDTH * 0.73, COURT_LENGTH * 0.82),
            "T": (HALF_COURT_X - 0.15, SERVICE_LINE_Y + 0.5),
        }
        for label, (x, y) in zones.items():
            cv2.putText(
                img,
                label,
                m2px(x, y),
                font,
                font_scale,
                (150, 150, 150),
                1,
                cv2.LINE_AA,
            )

    return img


def court_position_to_pixel(
    x_m: float,
    y_m: float,
    scale: int = DEFAULT_SCALE,
) -> tuple[int, int]:
    """Convert court position (meters) to pixel position on rendered court image.

    Args:
        x_m: X coordinate in meters (0 = left wall).
        y_m: Y coordinate in meters (0 = front wall).
        scale: Same scale used in render_court().

    Returns:
        (px_x, px_y) pixel coordinates on the court image.
    """
    padding = int(1.0 * scale)
    px = int(x_m * scale) + padding
    py = int(y_m * scale) + padding
    return (px, py)


def get_calibration_template() -> dict[str, tuple[float, float]]:
    """Get the court reference points for calibration overlay.

    Returns the most useful subset of reference points for manual calibration.
    """
    key_points = [
        "front_left",
        "front_right",
        "back_left",
        "back_right",
        "short_line_left",
        "short_line_right",
        "t_position",
        "half_court_back",
    ]
    return {k: COURT_REFERENCE_POINTS[k] for k in key_points}
