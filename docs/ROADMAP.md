# Roadmap Project

## Milestone 1 — Deteksi Landmark

Target:

```text
Webcam nyala
Landmark tangan muncul
Left/Right hand terbaca
```

File:

```text
src/realtime_landmark.py
```

---

## Milestone 2 — Dataset Root Note

Target:

```text
A, B, C, D, E, F, G
```

File:

```text
src/collect_dataset.py --type root
```

Output:

```text
data/root_landmarks.csv
```

---

## Milestone 3 — Train Root Model

Target:

```text
Model bisa mengenali root note tangan kiri.
```

File:

```text
src/train_root_model.py
```

Output:

```text
models/root_model.pkl
```

---

## Milestone 4 — Dataset Quality

Target basic:

```text
major
minor
```

Target lanjutan:

```text
7
maj7
sus4
add9
```

File:

```text
src/collect_dataset.py --type quality
```

Output:

```text
data/quality_landmarks.csv
```

---

## Milestone 5 — Train Quality Model

File:

```text
src/train_quality_model.py
```

Output:

```text
models/quality_model.pkl
```

---

## Milestone 6 — Realtime Chord Detector

Target:

```text
Tangan kiri + tangan kanan = chord
```

File:

```text
src/realtime_chord.py
```

---

## Milestone 7 — Stabilization

Tambahkan:

```text
confidence threshold
majority voting
smoothing 10-15 frame
```

---

## Milestone 8 — Advanced Features

Tambahan:

```text
audio chord
UI lebih bagus
rekam video hasil deteksi
export ke aplikasi web
mode latihan
mode quiz
```
