import math
from typing import List, Optional, Tuple


def normalize_landmarks(hand_landmarks) -> List[float]:
    """
    Mengubah 21 landmark tangan menjadi 63 fitur normal.

    Normalisasi:
    1. Wrist landmark index 0 dijadikan pusat.
    2. Semua titik dikurangi koordinat wrist.
    3. Semua nilai dibagi skala ukuran tangan.

    Tujuan:
    Gesture tetap terbaca walaupun posisi tangan bergeser,
    lebih dekat, atau lebih jauh dari kamera.
    """

    landmarks = []

    for lm in hand_landmarks.landmark:
        landmarks.append([lm.x, lm.y, lm.z])

    base_x, base_y, base_z = landmarks[0]

    normalized = []
    for x, y, z in landmarks:
        normalized.append([x - base_x, y - base_y, z - base_z])

    # Skala dari wrist ke middle finger MCP.
    # 0 = wrist, 9 = middle finger MCP.
    scale = math.sqrt(
        normalized[9][0] ** 2 +
        normalized[9][1] ** 2 +
        normalized[9][2] ** 2
    )

    if scale == 0:
        scale = 1.0

    features = []
    for x, y, z in normalized:
        features.extend([x / scale, y / scale, z / scale])

    return features


def get_display_handedness(raw_label: str) -> str:
    """
    Mengembalikan label tangan dari MediaPipe.
    Jika label tangan terasa kebalik, ubah mapping di sini.
    """

    return raw_label


def get_landmark_pixel_position(hand_landmarks, frame_width: int, frame_height: int, index: int = 0) -> Tuple[int, int]:
    """
    Mengambil posisi pixel dari landmark tertentu.
    Default index 0 = wrist.
    """

    lm = hand_landmarks.landmark[index]
    x = int(lm.x * frame_width)
    y = int(lm.y * frame_height)
    return x, y


def split_hands_by_label(results):
    """
    Mengubah hasil MediaPipe menjadi dictionary:
    {
        "Left": {
            "landmarks": ...,
            "score": ...
        },
        "Right": {
            "landmarks": ...,
            "score": ...
        }
    }

    Label sudah disesuaikan dengan tampilan selfie.
    """

    hands = {}

    if not results.multi_hand_landmarks or not results.multi_handedness:
        return hands

    for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
        raw_label = handedness.classification[0].label
        display_label = get_display_handedness(raw_label)
        score = handedness.classification[0].score

        hands[display_label] = {
            "landmarks": hand_landmarks,
            "score": score
        }

    return hands
