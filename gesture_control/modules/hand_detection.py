"""
modules/hand_detection.py
MediaPipe hand detection wrapper
Compatible with mediapipe 0.10.x
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Landmark index mapping
# ─────────────────────────────────────────────

class LM:
    WRIST = 0

    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4

    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8

    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12

    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16

    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


# ─────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────

@dataclass
class Landmark:
    x: float
    y: float
    z: float


@dataclass
class DetectedHand:
    landmarks: List[Landmark]
    handedness: str
    confidence: float
    bbox: Optional[Tuple[int, int, int, int]] = None


# ─────────────────────────────────────────────
# Hand detector
# ─────────────────────────────────────────────

class HandDetector:

    def __init__(

        self,

        max_hands: int = config.MP_MAX_HANDS,
        detection_confidence: float = config.MP_DETECTION_CONFIDENCE,
        tracking_confidence: float = config.MP_TRACKING_CONFIDENCE,

    ):

        self.mp_hands = mp.solutions.hands

        self.hands = self.mp_hands.Hands(

            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=config.MP_MODEL_COMPLEXITY,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,

        )

        self.mp_draw = mp.solutions.drawing_utils

        logger.info("HandDetector initialised")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


    # ─────────────────────────────────────────

    def detect(self, frame) -> List[DetectedHand]:

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.hands.process(rgb)

        if not results.multi_hand_landmarks:
            return []


        detected = []

        for hand_landmarks, handedness in zip(

            results.multi_hand_landmarks,
            results.multi_handedness,

        ):

            landmarks = [

                Landmark(lm.x, lm.y, lm.z)

                for lm in hand_landmarks.landmark

            ]

            detected.append(

                DetectedHand(

                    landmarks=landmarks,

                    handedness=handedness.classification[0].label,
                    confidence=handedness.classification[0].score,

                )

            )

        return detected


    # ─────────────────────────────────────────

    def draw_all_landmarks(self, frame, hands):
        """Draw landmarks using the already-detected hands (no re-inference)."""
        h_px, w_px = frame.shape[:2]
        for hand in hands:
            lm_coords = [
                (int(l.x * w_px), int(l.y * h_px))
                for l in hand.landmarks
            ]
            for connection in self.mp_hands.HAND_CONNECTIONS:
                pt1 = lm_coords[connection[0]]
                pt2 = lm_coords[connection[1]]
                cv2.line(frame, pt1, pt2, (128, 255, 0), 2)
            for pt in lm_coords:
                cv2.circle(frame, pt, 4, (0, 255, 128), -1)
        return frame


    # ─────────────────────────────────────────

    def close(self):

        self.hands.close()