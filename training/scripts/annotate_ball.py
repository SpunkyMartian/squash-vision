"""Ball position annotation tool for TrackNet training data.

Frame-by-frame annotation with click-to-mark ball position.
Outputs CSV in TrackNet format compatible with train_tracknet.py.

Usage:
    PYTHONPATH=src python training/scripts/annotate_ball.py <video.mp4> [--output data/annotations/ball/train/match_001]

Controls:
    Left click    — Mark ball position
    Right click   — Mark as not visible (ball occluded/off-screen)
    D / Right     — Next frame
    A / Left      — Previous frame
    W             — Skip forward 10 frames
    S             — Skip backward 10 frames
    Space         — Play/pause (auto-advance at reduced speed)
    Z             — Zoom toggle (2x around last click position)
    U             — Undo last annotation
    Q / Esc       — Save and quit
    R             — Toggle auto-run mode (predict from last known position)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


class BallAnnotator:
    """Interactive ball position annotator."""

    WINDOW_NAME = "Ball Annotator"
    DISPLAY_WIDTH = 1280
    DISPLAY_HEIGHT = 720

    def __init__(self, video_path: str, output_dir: str, start_frame: int = 0):
        self.video_path = video_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Video
        self.cap = cv2.VideoCapture(video_path)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.orig_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.orig_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # State
        self.current_frame = start_frame
        self.annotations: dict[int, tuple[int, float, float]] = {}  # frame -> (vis, x, y)
        self.zoom_active = False
        self.zoom_center = (self.orig_w // 2, self.orig_h // 2)
        self.playing = False
        self.last_click = None  # for zoom centering

        # Scale factors for mouse coordinate mapping
        self.scale_x = self.orig_w / self.DISPLAY_WIDTH
        self.scale_y = self.orig_h / self.DISPLAY_HEIGHT

        # Load existing annotations if present
        self._load_existing()

        # Create symlink to video if not already in output dir
        video_link = self.output_dir / Path(video_path).name
        if not video_link.exists():
            import contextlib

            with contextlib.suppress(OSError):
                video_link.symlink_to(Path(video_path).resolve())

        print(f"Video: {video_path}")
        print(f"  Resolution: {self.orig_w}x{self.orig_h} @ {self.fps}fps")
        print(f"  Frames: {self.total_frames}")
        print(f"  Existing annotations: {len(self.annotations)}")
        print(f"  Output: {self.output_dir / 'annotations.csv'}")
        print()
        print("Controls: click=mark ball, right-click=not visible, D/A=next/prev, Q=save+quit")

    def _load_existing(self) -> None:
        """Load existing annotations from CSV."""
        csv_path = self.output_dir / "annotations.csv"
        if csv_path.exists():
            with open(csv_path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    frame = int(row["Frame"])
                    vis = int(row["Visibility"])
                    x = float(row["X"])
                    y = float(row["Y"])
                    self.annotations[frame] = (vis, x, y)

    def _save(self) -> None:
        """Save annotations to CSV."""
        csv_path = self.output_dir / "annotations.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Frame", "Visibility", "X", "Y"])
            for frame in sorted(self.annotations.keys()):
                vis, x, y = self.annotations[frame]
                writer.writerow([frame, vis, f"{x:.1f}", f"{y:.1f}"])
        print(f"\nSaved {len(self.annotations)} annotations to {csv_path}")

    def _get_frame(self, frame_idx: int) -> np.ndarray | None:
        """Read a specific frame from the video."""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        return frame if ret else None

    def _render(self, frame: np.ndarray) -> np.ndarray:
        """Render the annotated display frame."""
        display = frame.copy()

        # Draw existing annotation for this frame
        if self.current_frame in self.annotations:
            vis, x, y = self.annotations[self.current_frame]
            if vis > 0:
                cv2.circle(display, (int(x), int(y)), 8, (0, 255, 255), 2)
                cv2.circle(display, (int(x), int(y)), 3, (0, 255, 255), -1)
                cv2.putText(
                    display, "BALL", (int(x) + 12, int(y) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
                )
            else:
                cv2.putText(
                    display, "NOT VISIBLE", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                )

        # Draw ball trail (last 20 annotated positions)
        trail_frames = sorted(
            [f for f in self.annotations if f <= self.current_frame and self.annotations[f][0] > 0],
        )[-20:]
        for i in range(1, len(trail_frames)):
            _, x1, y1 = self.annotations[trail_frames[i - 1]]
            _, x2, y2 = self.annotations[trail_frames[i]]
            alpha = i / len(trail_frames)
            color = (0, int(200 * alpha), int(255 * (1 - alpha)))
            cv2.line(display, (int(x1), int(y1)), (int(x2), int(y2)), color, 1, cv2.LINE_AA)

        # Zoom
        if self.zoom_active:
            zx, zy = self.zoom_center
            zh, zw = self.orig_h // 4, self.orig_w // 4
            y1 = max(0, zy - zh // 2)
            y2 = min(self.orig_h, zy + zh // 2)
            x1 = max(0, zx - zw // 2)
            x2 = min(self.orig_w, zx + zw // 2)
            crop = display[y1:y2, x1:x2]
            display = cv2.resize(crop, (self.orig_w, self.orig_h))

        # Resize for display
        display = cv2.resize(display, (self.DISPLAY_WIDTH, self.DISPLAY_HEIGHT))

        # HUD
        status = "ANNOTATED" if self.current_frame in self.annotations else "---"
        color = (0, 255, 0) if self.current_frame in self.annotations else (100, 100, 100)
        annotated_count = len(self.annotations)
        progress = self.current_frame / max(1, self.total_frames - 1) * 100

        cv2.putText(
            display,
            f"Frame {self.current_frame}/{self.total_frames - 1} ({progress:.1f}%) | "
            f"Annotated: {annotated_count} | {status}"
            f"{' | ZOOM' if self.zoom_active else ''}"
            f"{' | PLAYING' if self.playing else ''}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1,
        )

        # Progress bar
        bar_y = self.DISPLAY_HEIGHT - 20
        bar_w = self.DISPLAY_WIDTH - 20
        cv2.rectangle(display, (10, bar_y), (10 + bar_w, bar_y + 10), (50, 50, 50), -1)
        pos = int(bar_w * self.current_frame / max(1, self.total_frames - 1))
        cv2.rectangle(display, (10, bar_y), (10 + pos, bar_y + 10), (0, 200, 0), -1)

        # Mark annotated frames on progress bar
        for f in self.annotations:
            fx = 10 + int(bar_w * f / max(1, self.total_frames - 1))
            cv2.line(display, (fx, bar_y), (fx, bar_y + 10), (0, 255, 255), 1)

        return display

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        """Handle mouse events."""
        if event == cv2.EVENT_LBUTTONDOWN:
            # Left click: mark ball position
            if self.zoom_active:
                # Map zoomed coordinates back to original
                zx, zy = self.zoom_center
                zh, zw = self.orig_h // 4, self.orig_w // 4
                orig_x = (x * self.scale_x) / (self.orig_w / zw) + max(0, zx - zw // 2)
                orig_y = (y * self.scale_y) / (self.orig_h / zh) + max(0, zy - zh // 2)
            else:
                orig_x = x * self.scale_x
                orig_y = y * self.scale_y

            self.annotations[self.current_frame] = (1, orig_x, orig_y)
            self.last_click = (int(orig_x), int(orig_y))
            self.zoom_center = self.last_click

        elif event == cv2.EVENT_RBUTTONDOWN:
            # Right click: not visible
            self.annotations[self.current_frame] = (0, 0, 0)

    def run(self) -> None:
        """Run the annotation loop."""
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WINDOW_NAME, self.DISPLAY_WIDTH, self.DISPLAY_HEIGHT)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)

        frame = self._get_frame(self.current_frame)
        if frame is None:
            print("Error: could not read video")
            return

        while True:
            display = self._render(frame)
            cv2.imshow(self.WINDOW_NAME, display)

            wait_ms = int(1000 / self.fps) if self.playing else 0
            key = cv2.waitKey(max(1, wait_ms)) & 0xFF

            if self.playing and key == 255:  # no key pressed during play
                self.current_frame = min(self.current_frame + 1, self.total_frames - 1)
                frame = self._get_frame(self.current_frame)
                if frame is None:
                    self.playing = False
                continue

            if key == ord("q") or key == 27:  # Q or Esc
                self._save()
                break
            elif key == ord("d") or key == 83:  # D or Right arrow
                self.current_frame = min(self.current_frame + 1, self.total_frames - 1)
                frame = self._get_frame(self.current_frame)
            elif key == ord("a") or key == 81:  # A or Left arrow
                self.current_frame = max(self.current_frame - 1, 0)
                frame = self._get_frame(self.current_frame)
            elif key == ord("w"):  # Skip forward 10
                self.current_frame = min(self.current_frame + 10, self.total_frames - 1)
                frame = self._get_frame(self.current_frame)
            elif key == ord("s"):  # Skip backward 10
                self.current_frame = max(self.current_frame - 10, 0)
                frame = self._get_frame(self.current_frame)
            elif key == ord(" "):  # Space: play/pause
                self.playing = not self.playing
            elif key == ord("z"):  # Zoom toggle
                self.zoom_active = not self.zoom_active
            elif key == ord("u"):  # Undo
                if self.current_frame in self.annotations:
                    del self.annotations[self.current_frame]
            elif key == ord("r"):  # Auto-save periodically
                self._save()
                print("  (auto-saved)")

            if frame is None:
                frame = np.zeros((self.orig_h, self.orig_w, 3), dtype=np.uint8)

        cv2.destroyAllWindows()
        self.cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate ball positions for TrackNet training")
    parser.add_argument("video", help="Path to video file")
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output directory (default: data/annotations/ball/train/<video_name>)",
    )
    parser.add_argument("--start", type=int, default=0, help="Start frame")
    args = parser.parse_args()

    if args.output:
        output_dir = args.output
    else:
        video_name = Path(args.video).stem.replace(" ", "_")[:50]
        output_dir = f"data/annotations/ball/train/{video_name}"

    annotator = BallAnnotator(args.video, output_dir, start_frame=args.start)
    annotator.run()


if __name__ == "__main__":
    main()
