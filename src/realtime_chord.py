from collections import Counter, deque
import time
import winsound

import cv2
# pyrefly: ignore [missing-import]
import joblib
# pyrefly: ignore [missing-import]
import mediapipe as mp
import numpy as np

from chord_mapper import build_chord
from config import (
    BASE_DIR,
    CAMERA_HEIGHT,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CONFIDENCE_THRESHOLD,
    ENABLE_AUDIO,
    AUDIO_COOLDOWN_SECONDS,
    STABLE_CHORD_FRAMES,
    FULLSCREEN,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MODEL_COMPLEXITY,
    QUALITY_MODEL_PATH,
    ROOT_MODEL_PATH,
    SMOOTHING_WINDOW,
    WINDOW_NAME_CHORD,
)
from landmark_utils import normalize_landmarks, split_hands_by_label


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def load_model(path, name):
    if not path.exists():
        raise FileNotFoundError(
            f"{name} belum ditemukan: {path}\n"
            f"Train model dulu sebelum menjalankan realtime_chord.py"
        )

    return joblib.load(path)


def predict_with_confidence(model, features):
    X = np.array(features).reshape(1, -1)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[0]
        best_index = int(np.argmax(probabilities))
        label = str(model.classes_[best_index])
        confidence = float(probabilities[best_index])
        return label, confidence

    label = str(model.predict(X)[0])
    return label, 1.0


def smooth_prediction(history):
    if not history:
        return None

    counter = Counter(history)
    return counter.most_common(1)[0][0]


def get_stable_chord(history):
    """
    Chord dianggap stabil jika mayoritas frame terakhir sama.
    Ini lebih cepat daripada menunggu semua frame harus sama.
    """

    if len(history) < STABLE_CHORD_FRAMES:
        return None

    counter = Counter(history)
    chord, count = counter.most_common(1)[0]

    required_votes = max(2, int(STABLE_CHORD_FRAMES * 0.6))

    if count >= required_votes:
        return chord

    return None


def play_chord_sound(chord):
    sound_path = BASE_DIR / "assets" / "chord_sounds" / f"{chord}.wav"

    if not sound_path.exists():
        print(f"Sound not found: {sound_path}")
        return

    winsound.PlaySound(
        str(sound_path),
        winsound.SND_FILENAME | winsound.SND_ASYNC,
    )


def draw_transparent_box(frame, x1, y1, x2, y2, color=(0, 0, 0), alpha=0.45):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_text(
    frame,
    text,
    position,
    font_scale=0.8,
    color=(255, 255, 255),
    thickness=2,
    shadow=True,
):
    x, y = position

    if shadow:
        cv2.putText(
            frame,
            text,
            (x + 2, y + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thickness + 2,
            cv2.LINE_AA,
        )

    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_centered_text(
    frame,
    text,
    center_x,
    y,
    font_scale=2.0,
    color=(0, 255, 0),
    thickness=4,
):
    text_size, _ = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        thickness,
    )

    text_width = text_size[0]
    x = int(center_x - text_width / 2)

    draw_text(
        frame,
        text,
        (x, y),
        font_scale=font_scale,
        color=color,
        thickness=thickness,
    )


def draw_confidence_bar(frame, x, y, width, height, confidence):
    confidence = max(0.0, min(1.0, confidence))
    filled_width = int(width * confidence)

    cv2.rectangle(frame, (x, y), (x + width, y + height), (70, 70, 70), -1)

    if confidence >= 0.85:
        color = (0, 255, 0)
    elif confidence >= 0.70:
        color = (0, 200, 255)
    else:
        color = (0, 0, 255)

    cv2.rectangle(frame, (x, y), (x + filled_width, y + height), color, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 255, 255), 1)


def draw_bottom_card(frame, title, label, confidence, x, y, width, height):
    draw_transparent_box(frame, x, y, x + width, y + height, alpha=0.50)

    draw_text(
        frame,
        title,
        (x + 18, y + 30),
        font_scale=0.65,
        color=(210, 210, 210),
        thickness=2,
    )

    label_text = label if label else "-"
    label_color = (0, 255, 0) if label else (0, 80, 255)

    draw_text(
        frame,
        label_text,
        (x + 18, y + 72),
        font_scale=1.25,
        color=label_color,
        thickness=3,
    )

    draw_text(
        frame,
        f"{confidence:.2f}",
        (x + width - 85, y + 72),
        font_scale=0.75,
        color=(255, 255, 255),
        thickness=2,
    )

    draw_confidence_bar(
        frame,
        x + 18,
        y + height - 24,
        width - 36,
        12,
        confidence,
    )


def main():
    try:
        root_model = load_model(ROOT_MODEL_PATH, "Root model")
        quality_model = load_model(QUALITY_MODEL_PATH, "Quality model")
    except FileNotFoundError as error:
        print(error)
        return

    root_history = deque(maxlen=SMOOTHING_WINDOW)
    quality_history = deque(maxlen=SMOOTHING_WINDOW)

    stable_chord_history = deque(maxlen=STABLE_CHORD_FRAMES)

    last_played_chord = None
    last_play_time = 0.0
    audio_enabled = ENABLE_AUDIO

    missing_left_frames = 0
    missing_right_frames = 0
    max_missing_frames = 15

    cap = cv2.VideoCapture(CAMERA_INDEX)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not cap.isOpened():
        print("Kamera tidak ditemukan. Coba ubah CAMERA_INDEX di src/config.py.")
        return

    cv2.namedWindow(WINDOW_NAME_CHORD, cv2.WINDOW_NORMAL)

    if FULLSCREEN:
        cv2.setWindowProperty(
            WINDOW_NAME_CHORD,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN,
        )
    else:
        cv2.resizeWindow(WINDOW_NAME_CHORD, CAMERA_WIDTH, CAMERA_HEIGHT)

    previous_time = time.time()
    fps = 0.0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_NUM_HANDS,
        model_complexity=MODEL_COMPLEXITY,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    ) as hands:

        while True:
            success, frame = cap.read()

            if not success:
                print("Gagal membaca frame kamera.")
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))

            h, w, _ = frame.shape

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)
            detected_hands = split_hands_by_label(results)

            current_time = time.time()
            delta = current_time - previous_time
            previous_time = current_time

            if delta > 0:
                fps = 1.0 / delta

            root_label_current = None
            root_conf_current = 0.0
            quality_label_current = None
            quality_conf_current = 0.0

            has_left = "Left" in detected_hands
            has_right = "Right" in detected_hands

            if not has_left:
                missing_left_frames += 1
            else:
                missing_left_frames = 0

            if not has_right:
                missing_right_frames += 1
            else:
                missing_right_frames = 0

            if missing_left_frames > max_missing_frames:
                root_history.clear()

            if missing_right_frames > max_missing_frames:
                quality_history.clear()

            for hand_name, hand_data in detected_hands.items():
                hand_landmarks = hand_data["landmarks"]

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

                features = normalize_landmarks(hand_landmarks)

                if hand_name == "Left":
                    label, confidence = predict_with_confidence(root_model, features)
                    root_label_current = label
                    root_conf_current = confidence

                    if confidence >= CONFIDENCE_THRESHOLD:
                        root_history.append(label)

                elif hand_name == "Right":
                    label, confidence = predict_with_confidence(quality_model, features)
                    quality_label_current = label
                    quality_conf_current = confidence

                    if confidence >= CONFIDENCE_THRESHOLD:
                        quality_history.append(label)

            root_label_smooth = smooth_prediction(root_history)
            quality_label_smooth = smooth_prediction(quality_history)

            if root_label_smooth and quality_label_smooth:
                chord = build_chord(root_label_smooth, quality_label_smooth)
                status = "Chord detected"
                chord_color = (0, 255, 0)
                stable_chord_history.append(chord)
            else:
                chord = "Detecting..."
                status = "Show both hands clearly"
                chord_color = (0, 220, 255)
                stable_chord_history.clear()

                # Supaya jika tangan hilang lalu chord yang sama muncul lagi,
                # suara chord bisa diputar lagi.
                last_played_chord = None

            stable_chord = get_stable_chord(stable_chord_history)

            if audio_enabled and stable_chord:
                current_play_time = time.time()

                is_new_chord = stable_chord != last_played_chord
                cooldown_passed = (
                    current_play_time - last_play_time >= AUDIO_COOLDOWN_SECONDS
                )

                if is_new_chord and cooldown_passed:
                    play_chord_sound(stable_chord)
                    last_played_chord = stable_chord
                    last_play_time = current_play_time

            # Top bar
            draw_transparent_box(frame, 0, 0, w, 120, alpha=0.48)

            draw_text(
                frame,
                "HAND CHORD DETECTOR",
                (28, 38),
                font_scale=0.8,
                color=(255, 255, 255),
                thickness=2,
            )

            draw_text(
                frame,
                f"FPS: {fps:.1f}",
                (w - 150, 38),
                font_scale=0.7,
                color=(255, 255, 255),
                thickness=2,
            )

            draw_centered_text(
                frame,
                chord,
                center_x=w // 2,
                y=92,
                font_scale=2.0 if len(chord) <= 8 else 1.6,
                color=chord_color,
                thickness=4,
            )

            # Bottom bar
            bottom_h = 145
            draw_transparent_box(frame, 0, h - bottom_h, w, h, alpha=0.40)

            card_w = 360
            card_h = 105
            card_y = h - bottom_h + 20

            draw_bottom_card(
                frame,
                title="LEFT HAND / ROOT",
                label=root_label_smooth,
                confidence=root_conf_current,
                x=28,
                y=card_y,
                width=card_w,
                height=card_h,
            )

            draw_bottom_card(
                frame,
                title="RIGHT HAND / QUALITY",
                label=quality_label_smooth,
                confidence=quality_conf_current,
                x=w - card_w - 28,
                y=card_y,
                width=card_w,
                height=card_h,
            )

            audio_status = "ON" if audio_enabled else "OFF"

            draw_text(
                frame,
                (
                    f"{status} | Audio: {audio_status} | "
                    f"Press A audio | Press R replay | Press F fullscreen | Press Q quit"
                ),
                (420, h - 45),
                font_scale=0.65,
                color=(255, 255, 255),
                thickness=2,
            )

            cv2.imshow(WINDOW_NAME_CHORD, frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("a"):
                audio_enabled = not audio_enabled
                print(f"Audio enabled: {audio_enabled}")

            if key == ord("r"):
                if chord != "Detecting...":
                    play_chord_sound(chord)
                    last_played_chord = chord
                    last_play_time = time.time()
                    print(f"Replay chord: {chord}")

            if key == ord("f"):
                current_fullscreen = cv2.getWindowProperty(
                    WINDOW_NAME_CHORD,
                    cv2.WND_PROP_FULLSCREEN,
                )

                if current_fullscreen == cv2.WINDOW_FULLSCREEN:
                    cv2.setWindowProperty(
                        WINDOW_NAME_CHORD,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_NORMAL,
                    )
                    cv2.resizeWindow(WINDOW_NAME_CHORD, CAMERA_WIDTH, CAMERA_HEIGHT)
                else:
                    cv2.setWindowProperty(
                        WINDOW_NAME_CHORD,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN,
                    )

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()