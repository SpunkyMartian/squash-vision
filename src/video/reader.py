"""Video reading utilities.

Wraps OpenCV and supervision video I/O with convenient
frame extraction and metadata access.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import supervision as sv


@dataclass
class VideoMetadata:
    """Video file metadata."""

    path: str
    width: int
    height: int
    fps: float
    total_frames: int

    @property
    def duration_s(self) -> float:
        return self.total_frames / self.fps if self.fps > 0 else 0.0

    @property
    def resolution(self) -> str:
        return f"{self.width}x{self.height}"


class VideoReader:
    """Reads video files and provides frame access."""

    def __init__(self, video_path: str | Path):
        self.path = str(video_path)
        self._info = sv.VideoInfo.from_video_path(self.path)

    @property
    def metadata(self) -> VideoMetadata:
        return VideoMetadata(
            path=self.path,
            width=self._info.width,
            height=self._info.height,
            fps=self._info.fps,
            total_frames=self._info.total_frames or 0,
        )

    @property
    def fps(self) -> float:
        return self._info.fps

    @property
    def total_frames(self) -> int:
        return self._info.total_frames or 0

    def frames(self, start: int = 0, end: int | None = None):
        """Yield frames from the video.

        Args:
            start: Starting frame index.
            end: Ending frame index (exclusive). None = all frames.

        Yields:
            (frame_idx, frame) tuples where frame is BGR numpy array.
        """
        cap = cv2.VideoCapture(self.path)
        if start > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)

        idx = start
        while cap.isOpened():
            if end is not None and idx >= end:
                break
            ret, frame = cap.read()
            if not ret:
                break
            yield idx, frame
            idx += 1

        cap.release()

    def get_frame(self, frame_idx: int) -> np.ndarray | None:
        """Get a single frame by index.

        Args:
            frame_idx: Frame index to retrieve.

        Returns:
            BGR frame as numpy array, or None if invalid.
        """
        cap = cv2.VideoCapture(self.path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        return frame if ret else None

    def supervision_generator(self):
        """Get a supervision-compatible frame generator."""
        return sv.get_video_frames_generator(self.path)
