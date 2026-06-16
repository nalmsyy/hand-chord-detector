import argparse
import csv
from pathlib import Path

import cv2
# pyrefly: ignore [missing-import]
import mediapipe as mp

from config import (
    CAMERA_INDEX,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MODEL_COMPLEXITY,
    ROOT_DATASET_PATH,
    QUALITY_DATASET_PATH,
)
from chord_mapper import ROOT_KEYS, QUALITY_KEYS
from landmark_utils import normalize_landmarks, split_hands_by_label


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def ensure_csv_header(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and path.stat().st_size > 0:
        return

    header = ["label", "hand"]
    for i in range(21):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)


def append_sample(path: Path, label: str, hand: str, features):
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([label, hand] + features)


def get_args():
    parser = argparse.ArgumentParser(description="Collect hand gesture dataset.")
    parser.add_argument(
        "--type",
        choices=["root", "quality"],
        required=True,
        help="Dataset type: root untuk tangan kiri, quality untuk tangan kanan."
    )
    return parser.parse_args()


def main():
    args = get_args()

    if args.type == "root":
        dataset_path = ROOT_DATASET_PATH
        key_mapping = ROOT_KEYS
        required_hand = "Left"
        title = "Collect ROOT dataset - use LEFT hand"
    else:
        dataset_path = QUALITY_DATASET_PATH
        key_mapping = QUALITY_KEYS
        required_hand = "Right"
        title = "Collect QUALITY dataset - use RIGHT hand"

    ensure_csv_header(dataset_path)

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Kamera tidak ditemukan. Coba ubah CAMERA_INDEX di src/config.py.")
        return

    sample_count = 0
    last_saved_label = "-"

    print("=" * 60)
    print(title)
    print("=" * 60)
    print("Tombol tersedia:")
    for key_code, label in key_mapping.items():
        print(f"  {chr(key_code).upper()} = {label}")
    print("  Q = keluar")
    print("=" * 60)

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

            if required_hand in detected_hands:
                hand_landmarks = detected_hands[required_hand]["landmarks"]

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )

            cv2.putText(
                frame,
                f"Mode: {args.type.upper()} | Use {required_hand} hand",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                f"Samples saved: {sample_count} | Last: {last_saved_label}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                "Press label key to save sample, Q to quit",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            if required_hand not in detected_hands:
                cv2.putText(
                    frame,
                    f"{required_hand} hand not detected",
                    (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA
                )

            cv2.imshow(title, frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key in key_mapping:
                if required_hand not in detected_hands:
                    print(f"{required_hand} hand belum terdeteksi. Sample tidak disimpan.")
                    continue

                label = key_mapping[key]
                features = normalize_landmarks(detected_hands[required_hand]["landmarks"])
                append_sample(dataset_path, label, required_hand, features)

                sample_count += 1
                last_saved_label = label
                print(f"Saved sample #{sample_count}: {label}")

    cap.release()
    cv2.destroyAllWindows()

    print(f"Dataset tersimpan di: {dataset_path}")


if __name__ == "__main__":
    main()
