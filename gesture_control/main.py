import argparse
import logging
import sys
import time
from typing import Optional

import cv2
import pyautogui

import config
from modules.video_capture import VideoCapture
from modules.hand_detection import HandDetector
from modules.landmark_processor import LandmarkProcessor
from modules.gesture_classifier import GestureClassifier, ClassificationResult, Gesture
from modules.command_executor import CommandExecutor
from modules.ui_feedback import UIFeedback

pyautogui.FAILSAFE = False


def parse_args():
    parser = argparse.ArgumentParser(  
        description="Hand Gesture Based System Control"
    )

    parser.add_argument("--ml", action="store_true")
    parser.add_argument("--no-control", action="store_true")
 
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)

    parser.add_argument("--width", type=int, default=config.FRAME_WIDTH)
    parser.add_argument("--height", type=int, default=config.FRAME_HEIGHT)

    parser.add_argument("--debug", action="store_true")

    return parser.parse_args()


def setup_logging(debug: bool):

    level = logging.DEBUG if debug else getattr(logging, config.LOG_LEVEL)

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(name)-28s %(levelname)-8s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout)
        ],
    )


def main():

    args = parse_args()

    setup_logging(args.debug)

    logger = logging.getLogger("main")


    screen_w, screen_h = pyautogui.size()

    logger.info("Screen: %dx%d", screen_w, screen_h)


    cam = VideoCapture(
        args.camera,
        args.width,
        args.height
    )

    detector = HandDetector()

    processor = LandmarkProcessor()

    classifier = GestureClassifier()


    if args.ml:
        classifier.load_ml_model()


    executor = None if args.no_control else CommandExecutor(screen_w, screen_h)

    ui = None


    if not cam.open():

        logger.error("Cannot open camera")

        sys.exit(1)


    fw, fh = cam.frame_size

    ui = UIFeedback(fw, fh)


    logger.info("Press T to toggle gesture control")
    logger.info("Press Q to quit")


    frame_count = 0

    last_result: Optional[ClassificationResult] = None

    last_action = ""



    try:

        while True:

            ret, frame = cam.read()

            if not ret:
                continue


            hands = detector.detect(frame)


            if hands:

                processor.process_batch(hands, fw, fh)


                primary = max(hands, key=lambda h: h.confidence)

                result = classifier.classify(primary, fw, fh, all_hands=hands)

                last_result = result


                if config.SHOW_LANDMARKS:
                    detector.draw_all_landmarks(frame, hands)


                if executor:

                    last_action = executor.execute(
                        result,
                        primary,
                        fw,
                        fh
                    )


            frame = ui.draw(

                frame,

                hands,

                last_result,

                last_action,

                cam.measured_fps,

                executor.is_active if executor else False

            )


            cv2.imshow(
                "Gesture Control (T=ON/OFF, Q=Quit)",
                frame
            )


            key = cv2.waitKey(1) & 0xFF


            if key == ord("t"):

                if executor:
                    executor.toggle()
                print("CONTROL:", executor.is_active if executor else False)


            if key == ord("q"):

                break


            frame_count += 1


    finally:

        cam.release()

        cv2.destroyAllWindows()

 
if __name__ == "__main__":
    main()