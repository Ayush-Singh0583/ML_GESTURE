"""
modules/video_capture.py
Handles webcam initialisation and frame delivery.
Provides a context-manager interface for clean resource handling.
"""

import cv2
import logging
import time
from typing import Optional, Tuple

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

logger = logging.getLogger(__name__)


class VideoCapture:
    """
    Thread-safe OpenCV webcam wrapper.

    Usage:
        with VideoCapture() as cam:
            ret, frame = cam.read()
    """

    def __init__(
        self,
        camera_index: int = config.CAMERA_INDEX,
        width: int = config.FRAME_WIDTH,
        height: int = config.FRAME_HEIGHT,
        fps: int = config.TARGET_FPS,
    ):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self._cap: Optional[cv2.VideoCapture] = None

        # FPS tracking
        self._frame_times: list = []
        self._fps_window = 60  # rolling window size

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def open(self) -> bool:
        """Initialise the capture device. Returns True on success."""
        self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            logger.error("Cannot open camera index %d", self.camera_index)
            return False

        # Request preferred resolution and FPS (camera may ignore these)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)

        # Hardware buffer: keep at 1 to minimise latency
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
        logger.info(
            "Camera opened: %dx%d @ %.1f FPS (requested %dx%d @ %d)",
            actual_w, actual_h, actual_fps,
            self.width, self.height, self.fps,
        )
        return True

    def release(self):
        """Release the capture device."""
        if self._cap and self._cap.isOpened():
            self._cap.release()
            logger.info("Camera released")

    def __enter__(self):
        if not self.open():
            raise RuntimeError("Failed to open camera")
        return self

    def __exit__(self, *_):
        self.release()

    # ── Frame Access ──────────────────────────────────────────────────────────

    def read(self) -> Tuple[bool, Optional[cv2.Mat]]:
        """
        Capture and return one frame.
        Returns (success, frame_bgr).  Frame is horizontally flipped
        so that left/right match the user's perspective (mirror mode).
        """
        if self._cap is None or not self._cap.isOpened():
            return False, None

        ret, frame = self._cap.read()
        if not ret or frame is None:
            logger.warning("Empty frame received from camera")
            return False, None

        # Mirror horizontally — natural mapping for gesture control
        frame = cv2.flip(frame, 1)

        # Track FPS
        self._frame_times.append(time.monotonic())
        if len(self._frame_times) > self._fps_window:
            self._frame_times.pop(0)

        return True, frame

    @property
    def measured_fps(self) -> float:
        """Rolling average FPS over the last N frames."""
        if len(self._frame_times) < 2:
            return 0.0
        elapsed = self._frame_times[-1] - self._frame_times[0]
        return (len(self._frame_times) - 1) / elapsed if elapsed > 0 else 0.0

    @property
    def frame_size(self) -> Tuple[int, int]:
        """Returns (width, height) of actual captured frames."""
        if self._cap is None:
            return (self.width, self.height)
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()
