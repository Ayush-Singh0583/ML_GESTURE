from __future__ import annotations

import logging
import time
from enum import Enum, auto
from dataclasses import dataclass

import numpy as np

from modules.hand_detection import DetectedHand, LM
from modules.landmark_processor import LandmarkProcessor
import config

logger = logging.getLogger(__name__)

# ======================================================
# Gesture types
# ======================================================

class Gesture(Enum):
    NONE = auto()
    ON = auto()  # Gesture activation state
    OPEN_PALM = auto()
    CLOSED_FIST = auto()
    PINCH = auto()
    TWO_FINGER_SCROLL = auto()
    PEACE_SIGN = auto()
    THUMBS_UP = auto()
    INDEX_POINT = auto()
    SWIPE_LEFT = auto()
    SWIPE_RIGHT = auto()
    BOTH_HANDS_UP = auto()
    HAND_ROTATION = auto()

@dataclass
class ClassificationResult:
    gesture: Gesture
    confidence: float
    source: str
    raw_label: str

# ======================================================
# Classifier
# ======================================================

class GestureClassifier:
    def __init__(self):
        self.processor = LandmarkProcessor()
        self.ml_model = None
        self.label_encoder = None
        self.swipe_history = []
        self.swipe_window = 0.4
        logger.info("GestureClassifier initialised")

    # ==================================================

    def load_ml_model(
        self,
        model_path=config.MODEL_PATH,
        label_path=config.LABEL_PATH
    ):
        try:
            import joblib
            self.ml_model = joblib.load(model_path)
            self.label_encoder = joblib.load(label_path)
            logger.info("ML model loaded")
            return True
        except Exception as e:
            logger.warning("ML model not loaded: %s", e)
            return False

    # ==================================================

    def classify(
        self,
        hand: DetectedHand,
        frame_w,
        frame_h,
        all_hands=None
    ):
        lms = hand.landmarks

        # ✅ FIXED: GESTURE ON - Both hands detected AND raised (SIMPLIFIED)
        if all_hands and len(all_hands) >= 2:
            wrists_y = [h.landmarks[LM.WRIST].y for h in all_hands[:2]]
            fingers = [LandmarkProcessor.count_extended_fingers(h.landmarks) for h in all_hands[:2]]
            
            logger.debug(f"Hands: fingers={fingers}, wrists={wrists_y}")
            
            # Just needs BOTH HANDS with wrists y < 0.65 (upper screen) - NO palm requirement
            both_up = all(y < 0.65 for y in wrists_y)
            
            if both_up:
                logger.info("GESTURE TOGGLE TRIGGERED")

                return ClassificationResult(
                    Gesture.BOTH_HANDS_UP,
                    1.0,
                    "rule",
                    "both_hands_up"
                )


        # Single hand rule based detection
        rule_result = self.rule_based(lms)
        if rule_result.gesture != Gesture.NONE:
            return rule_result

        # ML fallback
        if self.ml_model:
            return self.ml_based(hand, frame_w, frame_h)

        return rule_result

    # ==================================================
    # RULE ENGINE (unchanged)
    # ==================================================

    def rule_based(self, lms):
        extended = LandmarkProcessor.count_extended_fingers(lms)
        pinch_dist = LandmarkProcessor.pinch_distance(lms)

        index_up = LandmarkProcessor.finger_extended(
            lms,
            LM.INDEX_TIP,
            LM.INDEX_PIP
        )
        middle_up = LandmarkProcessor.finger_extended(
            lms,
            LM.MIDDLE_TIP,
            LM.MIDDLE_PIP
        )
        ring_up = LandmarkProcessor.finger_extended(
            lms,
            LM.RING_TIP,
            LM.RING_PIP
        )
        pinky_up = LandmarkProcessor.finger_extended(
            lms,
            LM.PINKY_TIP,
            LM.PINKY_PIP
        )

        thumb_up = lms[LM.THUMB_TIP].y < lms[LM.THUMB_MCP].y

        # OPEN PALM
        if extended >= 4:
            return ClassificationResult(
                Gesture.OPEN_PALM,
                0.95,
                "rule",
                "palm"
            )

        # THUMBS UP (checked before FIST — both need extended==0,
        #            so ordering matters to avoid masking thumbs-up)
        if thumb_up and extended == 0:
            return ClassificationResult(
                Gesture.THUMBS_UP,
                0.94,
                "rule",
                "thumbs_up"
            )

        # FIST
        if extended == 0 and not thumb_up:
            return ClassificationResult(
                Gesture.CLOSED_FIST,
                0.93,
                "rule",
                "fist"
            )

        # TWO UP vs PEACE
        if index_up and middle_up:
            dist = abs(
                lms[LM.INDEX_TIP].x - lms[LM.MIDDLE_TIP].x
            )
            # fingers close → scroll
            if extended == 2 and dist < 0.07:
                return ClassificationResult(
                    Gesture.TWO_FINGER_SCROLL,
                    0.92,
                    "rule",
                    "two_up"
                )
            # fingers wide → screenshot
            if not ring_up and not pinky_up and dist >= 0.07:
                return ClassificationResult(
                    Gesture.PEACE_SIGN,
                    0.90,
                    "rule",
                    "peace"
                )

        # INDEX POINTER
        if index_up and not middle_up:
            return ClassificationResult(
                Gesture.INDEX_POINT,
                0.92,
                "rule",
                "index"
            )

        # PINCH
        if pinch_dist < config.PINCH_THRESHOLD:
            return ClassificationResult(
                Gesture.PINCH,
                0.91,
                "rule",
                "pinch"
            )

        swipe = self.detect_swipe(lms)
        if swipe:
            return swipe

        # NOTE: HAND_ROTATION has no rule-based detection.
        # It is only available via ML classification.

        return ClassificationResult(
            Gesture.NONE,
            0,
            "none",
            "none"
        )

    # ==================================================
    # SWIPE DETECTION (unchanged)
    # ==================================================

    def detect_swipe(self, lms):
        now = time.time()
        x = lms[LM.WRIST].x

        self.swipe_history.append((now, x))

        self.swipe_history = [
            s for s in self.swipe_history
            if now - s[0] < self.swipe_window
        ]

        if len(self.swipe_history) < 5:
            return None

        delta = self.swipe_history[-1][1] - self.swipe_history[0][1]

        if abs(delta) > config.SWIPE_MIN_DISPLACEMENT:
            self.swipe_history.clear()

            if delta > 0:
                return ClassificationResult(
                    Gesture.SWIPE_RIGHT,
                    0.85,
                    "rule",
                    "swipe_right"
                )
            else:
                return ClassificationResult(
                    Gesture.SWIPE_LEFT,
                    0.85,
                    "rule",
                    "swipe_left"
                )

        return None

    # ==================================================
    # ML FALLBACK (unchanged)
    # ==================================================

    def ml_based(self, hand, fw, fh):
        try:
            feat, _ = self.processor.process(hand, fw, fh)
            proba = self.ml_model.predict_proba([feat])[0]
            idx = np.argmax(proba)
            label = self.label_encoder.inverse_transform([idx])[0]
            confidence = float(proba[idx])

            if confidence < 0.55:
                return ClassificationResult(
                    Gesture.NONE,
                    confidence,
                    "ml",
                    label
                )

            gesture = label_to_gesture(label)

            return ClassificationResult(
                gesture,
                confidence,
                "ml",
                label
            )

        except Exception:
            return ClassificationResult(
                Gesture.NONE,
                0,
                "none",
                "none"
            )

# ======================================================
# ML LABEL MAPPING (updated)
# ======================================================

LABEL_MAP = {
    "fist": Gesture.CLOSED_FIST,
    "closed_fist": Gesture.CLOSED_FIST,
    "palm": Gesture.OPEN_PALM,
    "open_palm": Gesture.OPEN_PALM,
    "peace": Gesture.PEACE_SIGN,
    "peace_sign": Gesture.PEACE_SIGN,
    "thumbs_up": Gesture.THUMBS_UP,
    "thumbs up": Gesture.THUMBS_UP,
    "two_up": Gesture.TWO_FINGER_SCROLL,
    "two_up_inverted": Gesture.TWO_FINGER_SCROLL,
    "two_finger_scroll": Gesture.TWO_FINGER_SCROLL,
    "ok": Gesture.PINCH,
    "pinch": Gesture.PINCH,
    "index_point": Gesture.INDEX_POINT,
    "swipe_left": Gesture.SWIPE_LEFT,
    "swipe_right": Gesture.SWIPE_RIGHT,
    "hand_rotation": Gesture.HAND_ROTATION,
    "both_hands_up": Gesture.BOTH_HANDS_UP,
    "none": Gesture.NONE,
    "gesture_on": Gesture.ON,
}

def label_to_gesture(label):
    return LABEL_MAP.get(label, Gesture.NONE)