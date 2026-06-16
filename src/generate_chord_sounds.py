import math
import wave
from pathlib import Path

import numpy as np

from config import BASE_DIR


SAMPLE_RATE = 44100
DURATION = 1.2
VOLUME = 0.35

OUTPUT_DIR = BASE_DIR / "assets" / "chord_sounds"


NOTE_FREQUENCIES = {
    "C": 261.63,
    "D": 293.66,
    "E": 329.63,
    "F": 349.23,
    "G": 392.00,
    "A": 440.00,
    "B": 493.88,
}


INTERVALS = {
    "major": [0, 4, 7],
    "minor": [0, 3, 7],
    "7": [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11],
    "sus4": [0, 5, 7],
    "add9": [0, 4, 7, 14],
}


def semitone_to_frequency(root_frequency, semitone):
    return root_frequency * (2 ** (semitone / 12))


def generate_tone(frequency, duration):
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)

    # Gabungan sinus dasar + harmonic kecil agar tidak terlalu polos.
    tone = np.sin(2 * np.pi * frequency * t)
    tone += 0.25 * np.sin(2 * np.pi * frequency * 2 * t)

    return tone


def apply_fade(audio):
    fade_duration = 0.08
    fade_samples = int(SAMPLE_RATE * fade_duration)

    fade_in = np.linspace(0, 1, fade_samples)
    fade_out = np.linspace(1, 0, fade_samples)

    audio[:fade_samples] *= fade_in
    audio[-fade_samples:] *= fade_out

    return audio


def save_wav(path, audio):
    audio = audio / np.max(np.abs(audio))
    audio = audio * VOLUME

    audio_int16 = np.int16(audio * 32767)

    with wave.open(str(path), "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(audio_int16.tobytes())


def build_chord_name(root, quality):
    if quality == "major":
        return root

    if quality == "minor":
        return f"{root}m"

    return f"{root}{quality}"


def generate_chord(root, quality):
    root_frequency = NOTE_FREQUENCIES[root]
    intervals = INTERVALS[quality]

    chord_audio = np.zeros(int(SAMPLE_RATE * DURATION))

    for interval in intervals:
        frequency = semitone_to_frequency(root_frequency, interval)
        chord_audio += generate_tone(frequency, DURATION)

    chord_audio /= len(intervals)
    chord_audio = apply_fade(chord_audio)

    chord_name = build_chord_name(root, quality)
    output_path = OUTPUT_DIR / f"{chord_name}.wav"

    save_wav(output_path, chord_audio)

    return output_path


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    roots = ["A", "B", "C", "D", "E", "F", "G"]
    qualities = ["major", "minor", "7", "maj7", "sus4", "add9"]

    generated = []

    for root in roots:
        for quality in qualities:
            path = generate_chord(root, quality)
            generated.append(path)

    print("=" * 60)
    print("Chord sounds generated")
    print("=" * 60)

    for path in generated:
        print(path)

    print()
    print(f"Total: {len(generated)} files")


if __name__ == "__main__":
    main()