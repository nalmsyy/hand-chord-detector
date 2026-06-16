# Hand Chord Detector

Hand Chord Detector adalah aplikasi Python berbasis computer vision untuk mendeteksi chord musik menggunakan gesture tangan secara realtime melalui webcam.

Project ini menggunakan **MediaPipe Hands** untuk mendeteksi landmark tangan, lalu menggunakan model machine learning untuk mengklasifikasikan gesture menjadi chord. Sistem ini memakai konsep dua tangan:

```text
Tangan kiri  = Root note / nada dasar
Tangan kanan = Quality / jenis chord
Output       = Nama chord
```

Contoh:

```text
Kiri A + Kanan major = A
Kiri A + Kanan minor = Am
Kiri C + Kanan 7     = C7
Kiri G + Kanan maj7  = Gmaj7
Kiri E + Kanan sus4  = Esus4
Kiri D + Kanan add9  = Dadd9
```

---

## Fitur

* Deteksi tangan realtime menggunakan webcam.
* Deteksi 21 landmark tangan menggunakan MediaPipe.
* Deteksi tangan kiri dan tangan kanan.
* Klasifikasi root note A-G.
* Klasifikasi chord quality:

  * major
  * minor
  * 7
  * maj7
  * sus4
  * add9
* Output chord realtime.
* Tampilan fullscreen.
* Confidence score.
* Smoothing prediction agar hasil tidak mudah berubah-ubah.
* Audio chord otomatis saat chord terdeteksi.
* Tombol replay suara chord.
* Dataset gesture dapat direkam sendiri.
* Model dapat dilatih ulang sesuai gesture pengguna.

---

## Teknologi yang Digunakan

* Python
* OpenCV
* MediaPipe
* NumPy
* Pandas
* Scikit-learn
* Joblib
* Winsound

---

## Struktur Folder

```text
hand-chord-detector/
│
├── assets/
│   └── chord_sounds/
│       ├── A.wav
│       ├── Am.wav
│       ├── A7.wav
│       └── ...
│
├── data/
│   ├── root_landmarks.csv
│   └── quality_landmarks.csv
│
├── models/
│   ├── root_model.pkl
│   └── quality_model.pkl
│
├── src/
│   ├── config.py
│   ├── landmark_utils.py
│   ├── chord_mapper.py
│   ├── realtime_landmark.py
│   ├── collect_dataset.py
│   ├── train_root_model.py
│   ├── train_quality_model.py
│   ├── generate_chord_sounds.py
│   └── realtime_chord.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Cara Kerja Sistem

Alur kerja aplikasi:

```text
Webcam
↓
MediaPipe Hands
↓
Deteksi landmark tangan
↓
Normalisasi landmark
↓
Model klasifikasi root note
↓
Model klasifikasi chord quality
↓
Mapping root + quality
↓
Output chord realtime
↓
Play audio chord
```

Sistem tidak langsung melatih semua chord satu per satu. Sistem membagi chord menjadi dua bagian:

```text
Root note = A, B, C, D, E, F, G
Quality   = major, minor, 7, maj7, sus4, add9
```

Dengan cara ini, jumlah chord yang bisa dihasilkan menjadi lebih banyak dari kombinasi root dan quality.

Contoh:

```text
7 root × 6 quality = 42 chord
```

---

## Instalasi

### 1. Clone atau buka folder project

```bash
cd hand-chord-detector
```

### 2. Buat virtual environment

```bash
py -m venv .venv
```

### 3. Aktifkan virtual environment

Windows PowerShell:

```bash
.venv\Scripts\activate
```

### 4. Install library

```bash
pip install -r requirements.txt
```

Jika terjadi timeout saat install package, gunakan:

```bash
python -m pip install -r requirements.txt --default-timeout=300 --retries 10
```

---

## Catatan Versi MediaPipe

Project ini menggunakan API lama MediaPipe:

```python
mp.solutions.hands
```

Jika muncul error:

```text
AttributeError: module 'mediapipe' has no attribute 'solutions'
```

Gunakan versi MediaPipe yang mendukung `mp.solutions`:

```bash
python -m pip uninstall mediapipe -y
python -m pip install mediapipe==0.10.13 --default-timeout=300 --retries 10
```

Cek instalasi:

```bash
python -c "import mediapipe as mp; print(mp.__version__); print(hasattr(mp, 'solutions'))"
```

Output yang diharapkan:

```text
0.10.13
True
```

---

## Test Deteksi Landmark

Jalankan:

```bash
python src/realtime_landmark.py
```

Target:

```text
Webcam terbuka
Tangan terdeteksi
Landmark muncul
Label Left Hand / Right Hand muncul
```

Tekan:

```text
Q = keluar
```

Jika kamera tidak muncul, ubah `CAMERA_INDEX` di file:

```text
src/config.py
```

Contoh:

```python
CAMERA_INDEX = 0
```

ubah menjadi:

```python
CAMERA_INDEX = 1
```

atau:

```python
CAMERA_INDEX = 2
```

---

## Mapping Gesture

### Root Note — Tangan Kiri

| Root | Gesture                       | Tombol Dataset |
| ---- | ----------------------------- | -------------- |
| A    | Telapak terbuka               | A              |
| B    | Kepal / fist                  | B              |
| C    | Bentuk huruf C                | C              |
| D    | Telunjuk saja                 | D              |
| E    | Dua jari / V sign             | E              |
| F    | OK sign                       | F              |
| G    | Shaka / ibu jari + kelingking | G              |

### Quality — Tangan Kanan

| Quality | Gesture           | Tombol Dataset |
| ------- | ----------------- | -------------- |
| major   | Telapak terbuka   | M              |
| minor   | Kepal / fist      | N              |
| 7       | Telunjuk saja     | 7              |
| maj7    | Dua jari / V sign | J              |
| sus4    | Tiga jari         | S              |
| add9    | OK sign           | 9              |

---

## Rekam Dataset Root Note

Jalankan:

```bash
python src/collect_dataset.py --type root
```

Gunakan tangan kiri.

Tombol:

```text
A = simpan gesture root A
B = simpan gesture root B
C = simpan gesture root C
D = simpan gesture root D
E = simpan gesture root E
F = simpan gesture root F
G = simpan gesture root G
Q = keluar
```

Saran jumlah sample:

```text
Minimal prototype = 50 sample per gesture
Lebih stabil      = 200-300 sample per gesture
Sangat baik       = 500 sample per gesture
```

Dataset akan tersimpan di:

```text
data/root_landmarks.csv
```

---

## Train Root Model

Setelah dataset root selesai, jalankan:

```bash
python src/train_root_model.py
```

Output model:

```text
models/root_model.pkl
```

Contoh hasil training:

```text
ROOT MODEL TRAINING RESULT
Samples total : 350
Labels        : ['A', 'B', 'C', 'D', 'E', 'F', 'G']
Accuracy      : 1.0000
```

---

## Rekam Dataset Quality

Jalankan:

```bash
python src/collect_dataset.py --type quality
```

Gunakan tangan kanan.

Tombol:

```text
M = simpan gesture major
N = simpan gesture minor
7 = simpan gesture 7
J = simpan gesture maj7
S = simpan gesture sus4
9 = simpan gesture add9
Q = keluar
```

Dataset akan tersimpan di:

```text
data/quality_landmarks.csv
```

---

## Train Quality Model

Setelah dataset quality selesai, jalankan:

```bash
python src/train_quality_model.py
```

Output model:

```text
models/quality_model.pkl
```

---

## Generate Suara Chord

Sebelum menjalankan realtime detector dengan audio, generate file suara chord terlebih dahulu:

```bash
python src/generate_chord_sounds.py
```

File suara akan dibuat otomatis di:

```text
assets/chord_sounds/
```

Contoh file yang dihasilkan:

```text
A.wav
Am.wav
A7.wav
Amaj7.wav
Asus4.wav
Aadd9.wav
C.wav
Cm.wav
C7.wav
Cmaj7.wav
Csus4.wav
Cadd9.wav
```

---

## Jalankan Realtime Chord Detector

Setelah model dan audio tersedia, jalankan:

```bash
python src/realtime_chord.py
```

Kontrol keyboard:

```text
A = audio ON/OFF
R = replay suara chord saat ini
F = fullscreen/window
Q = keluar
```

---

## Contoh Output Chord

| Tangan Kiri | Tangan Kanan | Output |
| ----------- | ------------ | ------ |
| A           | major        | A      |
| A           | minor        | Am     |
| C           | 7            | C7     |
| G           | maj7         | Gmaj7  |
| E           | sus4         | Esus4  |
| D           | add9         | Dadd9  |

Chord yang dapat dihasilkan:

```text
A, B, C, D, E, F, G
Am, Bm, Cm, Dm, Em, Fm, Gm
A7, B7, C7, D7, E7, F7, G7
Amaj7, Bmaj7, Cmaj7, Dmaj7, Emaj7, Fmaj7, Gmaj7
Asus4, Bsus4, Csus4, Dsus4, Esus4, Fsus4, Gsus4
Aadd9, Badd9, Cadd9, Dadd9, Eadd9, Fadd9, Gadd9
```

---

## Konfigurasi Project

Pengaturan utama ada di:

```text
src/config.py
```

Contoh konfigurasi:

```python
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
FULLSCREEN = True

CONFIDENCE_THRESHOLD = 0.60
SMOOTHING_WINDOW = 4

ENABLE_AUDIO = True
AUDIO_COOLDOWN_SECONDS = 0.45
STABLE_CHORD_FRAMES = 3
```

Jika deteksi terasa lambat, ubah:

```python
SMOOTHING_WINDOW = 3
STABLE_CHORD_FRAMES = 2
AUDIO_COOLDOWN_SECONDS = 0.3
```

Jika deteksi terlalu sering berubah-ubah, naikkan lagi:

```python
SMOOTHING_WINDOW = 6
STABLE_CHORD_FRAMES = 5
AUDIO_COOLDOWN_SECONDS = 0.8
```

Jika FPS rendah, turunkan resolusi:

```python
CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540
```

---

## Tips Agar Deteksi Lebih Akurat

Saat merekam dataset, jangan hanya diam di satu posisi. Variasikan posisi tangan:

```text
Tangan agak dekat kamera
Tangan agak jauh kamera
Tangan agak ke kiri
Tangan agak ke kanan
Tangan sedikit miring
Cahaya terang
Cahaya sedang
Jari tegas
Jari agak rileks
```

Jika gesture tertentu sering tertukar, tambahkan sample untuk gesture tersebut.

Contoh:

```text
Jika Dadd9 sering terbaca D7:
- Tambahkan 100 sample untuk add9
- Tambahkan 100 sample untuk 7
- Train ulang quality model
```

Train ulang:

```bash
python src/train_quality_model.py
```

---

## Troubleshooting

### Kamera tidak muncul

Ubah `CAMERA_INDEX` di `src/config.py`:

```python
CAMERA_INDEX = 0
```

coba ubah ke:

```python
CAMERA_INDEX = 1
```

atau:

```python
CAMERA_INDEX = 2
```

---

### Error `mediapipe has no attribute solutions`

Install ulang MediaPipe versi yang sesuai:

```bash
python -m pip uninstall mediapipe -y
python -m pip install mediapipe==0.10.13 --default-timeout=300 --retries 10
```

---

### Chord tidak keluar

Pastikan dua model sudah ada:

```text
models/root_model.pkl
models/quality_model.pkl
```

Jika belum ada, jalankan:

```bash
python src/train_root_model.py
python src/train_quality_model.py
```

---

### Suara tidak keluar

Pastikan file `.wav` sudah dibuat:

```bash
dir assets\chord_sounds
```

Jika belum ada, jalankan:

```bash
python src/generate_chord_sounds.py
```

---

### Deteksi terlalu lambat

Ubah konfigurasi di `src/config.py`:

```python
SMOOTHING_WINDOW = 3
STABLE_CHORD_FRAMES = 2
AUDIO_COOLDOWN_SECONDS = 0.3
```

---

### Deteksi terlalu sering salah

Tambahkan dataset untuk gesture yang salah, lalu train ulang model.

Root:

```bash
python src/collect_dataset.py --type root
python src/train_root_model.py
```

Quality:

```bash
python src/collect_dataset.py --type quality
python src/train_quality_model.py
```

---

## Status Project

Project ini sudah mencapai tahap working prototype dengan fitur utama:

```text
Realtime hand landmark detection
Gesture classification
Chord generation
Fullscreen UI
Audio chord playback
```

Project dapat digunakan sebagai demo computer vision untuk deteksi chord berbasis gesture tangan.

---

## Pengembangan Selanjutnya

Beberapa fitur yang dapat dikembangkan:

```text
Record video demo ke file .mp4
Tambahkan chord dim dan aug
Tambahkan mode latihan chord
Tambahkan mode quiz
Tambahkan GUI desktop
Export ke aplikasi web
Gunakan model neural network
Tambahkan dataset dari beberapa orang
Tambahkan suara chord dari instrumen asli
```

---

## Lisensi

Project ini dibuat untuk kebutuhan pembelajaran dan prototype computer vision.
