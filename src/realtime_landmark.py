import cv2
import mediapipe as mp

from config import (
    CAMERA_INDEX,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MODEL_COMPLEXITY,
    WINDOW_NAME_LANDMARK,
)
from landmark_utils import get_landmark_pixel_position, split_hands_by_label


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Kamera tidak ditemukan. Coba ubah CAMERA_INDEX di src/config.py.")
        return

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_NUM_HANDS,
        model_complexity=MODEL_COMPLEXITY,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE
    ) as hands:

        while True:
            success, frame = cap.read()

            if not success:
                print("Gagal membaca frame kamera.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = hands.process(rgb_frame)
            detected_hands = split_hands_by_label(results)

            h, w, _ = frame.shape

            for label, hand_data in detected_hands.items():
                hand_landmarks = hand_data["landmarks"]
                score = hand_data["score"]

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )

                x, y = get_landmark_pixel_position(hand_landmarks, w, h, index=0)

                cv2.putText(
                    frame,
                    f"{label} Hand {score:.2f}",
                    (x - 40, y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

            cv2.putText(
                frame,
                "Press Q to quit",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.imshow(WINDOW_NAME_LANDMARK, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
