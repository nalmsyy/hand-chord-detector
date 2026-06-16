# Gesture Mapping

Project ini memakai konsep:

```text
Tangan kiri  = root note
Tangan kanan = chord quality
```

---

## Root Note — Tangan Kiri

| Root | Gesture Saran |
|---|---|
| A | Telapak terbuka, 5 jari |
| B | Kepal / fist |
| C | Bentuk huruf C |
| D | Telunjuk saja |
| E | Dua jari / V sign |
| F | OK sign |
| G | Shaka / ibu jari + kelingking |

---

## Quality — Tangan Kanan

| Quality | Gesture Saran |
|---|---|
| major | Telapak terbuka |
| minor | Kepal / fist |
| 7 | Telunjuk saja |
| maj7 | Dua jari / V sign |
| sus4 | Tiga jari |
| add9 | OK sign |

---

## Output Chord

| Root | Quality | Output |
|---|---|---|
| C | major | C |
| C | minor | Cm |
| C | 7 | C7 |
| C | maj7 | Cmaj7 |
| C | sus4 | Csus4 |
| C | add9 | Cadd9 |
| D | add9 | Dadd9 |
| E | sus4 | Esus4 |
| G | maj7 | Gmaj7 |

---

## Tips Agar Gesture Mudah Terdeteksi

1. Jangan gunakan gesture yang terlalu mirip.
2. Pastikan tiap gesture punya bentuk jari yang berbeda.
3. Ambil dataset dari banyak variasi posisi.
4. Gunakan minimal 300 sample per gesture.
5. Kalau accuracy rendah, ubah gesture atau tambah dataset.
