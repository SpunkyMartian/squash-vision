"""Heat map generation for player positions and ball placements.

Generates 2D top-down court heat maps showing:
- Player position density
- Shot placement distribution
- Ball bounce locations
- Movement flow paths
"""

from __future__ import annotations

import cv2
import numpy as np

from core.court import DEFAULT_SCALE, court_position_to_pixel, render_court
from core.models import CourtPosition


class HeatmapGenerator:
    """Generates heat map visualizations on a 2D court template.

    Supports multiple heat map types and can generate per-rally,
    per-game, or per-match aggregated views.
    """

    def __init__(
        self,
        scale: int = DEFAULT_SCALE,
        blur_radius: int = 25,
        opacity: float = 0.6,
    ):
        """
        Args:
            scale: Pixels per meter for the court rendering.
            blur_radius: Gaussian blur radius for heat map smoothing.
            opacity: Heat map overlay opacity (0.0–1.0).
        """
        self.scale = scale
        self.blur_radius = blur_radius
        self.opacity = opacity

    def player_position_heatmap(
        self,
        positions: list[CourtPosition],
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """Generate a heat map of player positions.

        Args:
            positions: List of court positions over time.
            colormap: OpenCV colormap to use.

        Returns:
            BGR image of court with heat map overlay.
        """
        court = render_court(scale=self.scale, show_labels=True)
        h, w = court.shape[:2]

        # Build density map
        density = np.zeros((h, w), dtype=np.float32)
        for pos in positions:
            px, py = court_position_to_pixel(pos.x, pos.y, self.scale)
            if 0 <= px < w and 0 <= py < h:
                density[py, px] += 1.0

        if density.max() == 0:
            return court

        # Gaussian blur for smooth heat map
        blur_size = self.blur_radius * 2 + 1
        density = cv2.GaussianBlur(density, (blur_size, blur_size), 0)

        # Normalize to 0-255
        density = (density / density.max() * 255).astype(np.uint8)

        # Apply colormap
        heatmap = cv2.applyColorMap(density, colormap)

        # Overlay on court (only where density > 0)
        mask = density > 10
        result = court.copy()
        result[mask] = cv2.addWeighted(court[mask], 1 - self.opacity, heatmap[mask], self.opacity, 0)

        return result

    def comparison_heatmap(
        self,
        positions_a: list[CourtPosition],
        positions_b: list[CourtPosition],
        label_a: str = "Player A",
        label_b: str = "Player B",
    ) -> np.ndarray:
        """Generate side-by-side heat maps comparing two players.

        Args:
            positions_a: Player A court positions.
            positions_b: Player B court positions.
            label_a: Player A name/label.
            label_b: Player B name/label.

        Returns:
            BGR image with two courts side by side.
        """
        heatmap_a = self.player_position_heatmap(
            positions_a, colormap=cv2.COLORMAP_HOT
        )
        heatmap_b = self.player_position_heatmap(
            positions_b, colormap=cv2.COLORMAP_OCEAN
        )

        # Add labels
        cv2.putText(
            heatmap_a,
            label_a,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            heatmap_b,
            label_b,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        # Side by side with a separator
        separator = np.full((heatmap_a.shape[0], 4, 3), 100, dtype=np.uint8)
        combined = np.hstack([heatmap_a, separator, heatmap_b])

        return combined

    def movement_flow_map(
        self,
        positions: list[CourtPosition],
        line_color: tuple[int, int, int] = (0, 255, 128),
        line_thickness: int = 1,
        trail_fade: bool = True,
    ) -> np.ndarray:
        """Generate a movement flow map showing player paths.

        Args:
            positions: Ordered list of court positions over time.
            line_color: BGR color for movement lines.
            line_thickness: Line width.
            trail_fade: Whether to fade older movements.

        Returns:
            BGR image of court with movement trails.
        """
        court = render_court(scale=self.scale)

        if len(positions) < 2:
            return court

        for i in range(1, len(positions)):
            p1 = court_position_to_pixel(positions[i - 1].x, positions[i - 1].y, self.scale)
            p2 = court_position_to_pixel(positions[i].x, positions[i].y, self.scale)

            if trail_fade:
                alpha = i / len(positions)
                color = tuple(int(c * alpha) for c in line_color)
            else:
                color = line_color

            cv2.line(court, p1, p2, color, line_thickness, cv2.LINE_AA)

        return court

    def shot_placement_heatmap(
        self,
        ball_positions: list[CourtPosition],
        colormap: int = cv2.COLORMAP_INFERNO,
    ) -> np.ndarray:
        """Generate a heat map of where shots land on the court.

        Args:
            ball_positions: Ball bounce/landing positions.
            colormap: OpenCV colormap.

        Returns:
            BGR image with shot placement heat map.
        """
        return self.player_position_heatmap(ball_positions, colormap=colormap)
