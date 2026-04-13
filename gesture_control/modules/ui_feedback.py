from __future__ import annotations
from collections import deque
from typing import List, Optional
import time

import cv2
import numpy as np

from modules.hand_detection import DetectedHand
from modules.gesture_classifier import ClassificationResult, Gesture
import config


class UIFeedback:

    def __init__(self, frame_w: int, frame_h: int):
        self.fw = frame_w
        self.fh = frame_h

        self._action_log: deque = deque(maxlen=5)
        self._fps_smoothed = 0.0

        # 🔥 NEW: stable gesture display
        self._last_gesture = None
        self._last_time = time.time()

    def draw(
        self,
        frame: np.ndarray,
        hands: List[DetectedHand],
        result: Optional[ClassificationResult],
        action: str,
        fps: float,
        is_active: bool,
    ) -> np.ndarray:

        # 🔥 Smooth FPS
        self._fps_smoothed = 0.85 * self._fps_smoothed + 0.15 * fps

        if config.SHOW_LANDMARKS:
            for hand in hands:
                self._draw_bbox(frame, hand)

        if config.SHOW_FPS:
            self._draw_fps(frame)

        if config.SHOW_MODE_INDICATOR:
            self._draw_mode(frame, is_active)

        # 🔥 Stable gesture display (ANTI-FLICKER)
        if config.SHOW_GESTURE_LABEL and result and result.gesture != Gesture.NONE:
            if result.confidence > 0.65:
                self._last_gesture = result
                self._last_time = time.time()

        # Show last gesture for 0.5 sec
        if self._last_gesture and time.time() - self._last_time < 0.5:
            self._draw_gesture_label(frame, self._last_gesture)

        # Log actions
        if action and action not in ("Idle", "Gesture control OFF"):
            self._action_log.appendleft(action)

        self._draw_action_log(frame)
        self._draw_legend(frame, is_active)

        return frame

    # ─────────────────────────────────────────────────────────────

    def _draw_bbox(self, frame, hand):
        if hand.bbox is None:
            return

        x, y, w, h = hand.bbox
        colour = config.ACTIVE_COLOUR

        cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)

        label = f"{hand.handedness} {hand.confidence:.0%}"
        cv2.putText(frame, label, (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)

    def _draw_fps(self, frame):
        text = f"FPS: {self._fps_smoothed:.1f}"
        cv2.putText(frame, text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    config.LANDMARK_COLOUR, 2)

    def _draw_mode(self, frame, is_active):
        colour = config.ACTIVE_COLOUR if is_active else config.INACTIVE_COLOUR
        label = "GESTURE: ON" if is_active else "GESTURE: OFF"

        cv2.putText(frame, label, (self.fw - 200, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

    def _draw_gesture_label(self, frame, result):
        text = f"{result.raw_label.upper()} ({result.confidence:.0%})"

        cv2.putText(frame, text,
                    (self.fw // 2 - 150, self.fh - 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    config.LABEL_TEXT_COLOUR,
                    2)

    def _draw_action_log(self, frame):
        for i, entry in enumerate(self._action_log):
            cv2.putText(frame, entry,
                        (10, self.fh - 10 - i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (180, 200, 180),
                        1)

    def _draw_legend(self, frame, is_active):
        if not is_active:
            cv2.putText(frame, "Show BOTH HANDS to enable",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (150, 150, 150),
                        1)
            return

        lines = [
            "Palm -> hover cursor",
            "Fist -> click / open",
            "Pinch -> right click",
            "2 fingers -> drag select",
            "Swipe -> navigation",
        ]

        for i, line in enumerate(lines):
            cv2.putText(frame, line,
                        (self.fw - 220, 50 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (180, 200, 180),
                        1)