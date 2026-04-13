"""
modules/landmark_processor.py
Transforms raw MediaPipe landmarks into normalised feature vectors
ready for the gesture classifier.

Pipeline per hand:
  1. Extract pixel coordinates from normalised landmarks
  2. Compute bounding box
  3. Translate landmarks so wrist = origin
  4. Scale so the bounding box diagonal = 1.0  (scale-invariant)
  5. Flatten to 1-D numpy array (63 features: 21 × [x, y, z])
"""

from __future__ import annotations
from typing import List, Tuple, Optional
import numpy as np

from modules.hand_detection import DetectedHand, Landmark, LM
import config


class LandmarkProcessor:
    """
    Stateless processor: converts DetectedHand → feature vector + bbox.
    All values are scale- and translation-invariant after normalisation.
    """

    def process(
        self,
        hand: DetectedHand,
        frame_w: int,
        frame_h: int,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Returns:
            feature_vector : np.ndarray of shape (63,)   — normalised landmarks
            bbox           : (x, y, w, h) in pixel coords
        """
        lms = hand.landmarks

        # ── 1. Pixel coordinates ──────────────────────────────────────────────
        px = np.array([[lm.x * frame_w, lm.y * frame_h, lm.z] for lm in lms])

        # ── 2. Bounding box ───────────────────────────────────────────────────
        x_min, y_min = px[:, 0].min(), px[:, 1].min()
        x_max, y_max = px[:, 0].max(), px[:, 1].max()
        pad = 20
        bbox = (
            max(0, int(x_min) - pad),
            max(0, int(y_min) - pad),
            min(frame_w, int(x_max - x_min) + pad * 2),
            min(frame_h, int(y_max - y_min) + pad * 2),
        )

        # ── 3. Translate: wrist → origin ──────────────────────────────────────
        wrist = px[LM.WRIST].copy()
        px_norm = px - wrist

        # ── 4. Scale: bounding box diagonal → 1 ──────────────────────────────
        diag = np.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2)
        if diag > 0:
            px_norm /= diag

        # ── 5. Flatten ────────────────────────────────────────────────────────
        feature_vector = px_norm.flatten().astype(np.float32)

        # Attach bbox to hand object for UI module
        hand.bbox = bbox

        return feature_vector, bbox

    def process_batch(
        self,
        hands: List[DetectedHand],
        frame_w: int,
        frame_h: int,
    ) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        return [self.process(h, frame_w, frame_h) for h in hands]

    # ── Derived Geometry Helpers ───────────────────────────────────────────────
    # These are used by the rule-based classifier (no ML needed).

    @staticmethod
    def finger_extended(lms: List[Landmark], finger_tip: int, finger_pip: int) -> bool:
        """
        True when a finger is extended (tip above PIP in y-axis).
        Note: y increases downward in image space.
        """
        return lms[finger_tip].y < lms[finger_pip].y

    @staticmethod
    def all_four_fingers_extended(lms: List[Landmark]) -> bool:
        """
        True when all four fingers (index, middle, ring, pinky) are extended.
        Thumb is excluded because its extension axis differs (lateral vs vertical).
        """
        tips_pips = [
            (LM.INDEX_TIP,  LM.INDEX_PIP),
            (LM.MIDDLE_TIP, LM.MIDDLE_PIP),
            (LM.RING_TIP,   LM.RING_PIP),
            (LM.PINKY_TIP,  LM.PINKY_PIP),
        ]
        return all(LandmarkProcessor.finger_extended(lms, t, p) for t, p in tips_pips)

    @staticmethod
    def all_fingers_curled(lms: List[Landmark]) -> bool:
        tips_mcps = [
            (LM.INDEX_TIP,  LM.INDEX_MCP),
            (LM.MIDDLE_TIP, LM.MIDDLE_MCP),
            (LM.RING_TIP,   LM.RING_MCP),
            (LM.PINKY_TIP,  LM.PINKY_MCP),
        ]
        return all(lms[tip].y > lms[mcp].y for tip, mcp in tips_mcps)

    @staticmethod
    def euclidean_distance(a: Landmark, b: Landmark) -> float:
        return float(np.sqrt((a.x - b.x)**2 + (a.y - b.y)**2 + (a.z - b.z)**2))

    @staticmethod
    def pinch_distance(lms: List[Landmark]) -> float:
        """Distance between thumb tip and index tip (normalised coords)."""
        return LandmarkProcessor.euclidean_distance(
            lms[LM.THUMB_TIP], lms[LM.INDEX_TIP]
        )

    @staticmethod
    def hand_rotation_angle(lms: List[Landmark]) -> float:
        """
        Angle of the hand (wrist → middle MCP vector) in degrees.
        Useful for mapping hand tilt to volume control.
        """
        dx = lms[LM.MIDDLE_MCP].x - lms[LM.WRIST].x
        dy = lms[LM.MIDDLE_MCP].y - lms[LM.WRIST].y
        return float(np.degrees(np.arctan2(dy, dx)))

    @staticmethod
    def index_tip_coords(lms: List[Landmark]) -> Tuple[float, float]:
        return lms[LM.INDEX_TIP].x, lms[LM.INDEX_TIP].y

    @staticmethod
    def wrist_coords(lms: List[Landmark]) -> Tuple[float, float]:
        return lms[LM.WRIST].x, lms[LM.WRIST].y

    @staticmethod
    def count_extended_fingers(lms: List[Landmark], include_thumb: bool = False) -> int:
        """
        Count extended fingers (index, middle, ring, pinky).
        Thumb is excluded by default because its extension check differs
        (lateral movement: THUMB_TIP.y < THUMB_MCP.y).
        Set include_thumb=True to add thumb to the count.
        """
        fingers = [
            (LM.INDEX_TIP,  LM.INDEX_PIP),
            (LM.MIDDLE_TIP, LM.MIDDLE_PIP),
            (LM.RING_TIP,   LM.RING_PIP),
            (LM.PINKY_TIP,  LM.PINKY_PIP),
        ]
        count = sum(1 for t, p in fingers if lms[t].y < lms[p].y)
        if include_thumb and lms[LM.THUMB_TIP].y < lms[LM.THUMB_MCP].y:
            count += 1
        return count
