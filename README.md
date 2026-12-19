# Pengenalan Objek dengan Metode Klasik dan *Deep Learning* (`objrec`)

Aplikasi GUI berbasis Python untuk Tugas 4 IF4073 Pemrosesan Citra Digital, Semester I tahun 2026/2027, Program Studi Teknik Informatika ITB. Program ini mengenali gestur batu, gunting, dan kertas (*rock-paper-scissors*, 3 kelas) serta kartu remi standar tanpa Joker (52 kelas utuh) memakai pendekatan pengolahan citra klasik dan YOLOv11n. Antarmuka PySide6 menyatukan pengujian citra tunggal beserta tahapan pemrosesan antaranya dengan deteksi kamera *real-time* untuk kedua permasalahan.

**Anggota Kelompok:**
- Joel Hotlan Haris Siahaan (13523025)
- Ivant Samuel Silaban (13523129)

## Dependensi dan Lingkungan

Lingkungan Python dikelola dengan `uv` dan direproduksi lewat `pyproject.toml` serta `uv.lock`.

- **Python:** `>= 3.12` (tercatat pada `.python-version`: `3.12`)
- **Pustaka utama:**
  - `opencv-python>=4.10,<5` (dikunci di bawah versi 5 agar `cv2.CascadeClassifier` untuk Viola-Jones tetap tersedia)
  - `numpy>=2.5.5`
  - `scikit-image>=0.26.0`
  - `scikit-learn>=1.9.1`
  - `ultralytics>=8.4.225`
  - `torch` dan `torchvision` (indeks `pytorch-cu130`; berjalan otomatis di CPU bila perangkat tidak memiliki GPU NVIDIA)
  - `pyside6>=6.12.1`
  - `matplotlib>=3.11.2`, `pyyaml>=6.0.4`

## Model yang Digunakan

Seluruh artefak model terlatih tersimpan di direktori `models/` sehingga program langsung berjalan tanpa pelatihan ulang.

| Permasalahan | Metode | Artefak Model | Ringkasan Metode |
|---|---|---|---|
| Gestur RPS (3 kelas) | Klasik | `models/rps_classic/pipeline.joblib`, `config.json` | Segmentasi kulit YCrCb-HSV, penghapusan wajah Viola-Jones, HOG + 11 fitur bentuk kontur, SVM RBF |
| Kartu Remi (52 kelas) | Klasik | `models/cards_classic/pipeline.joblib`, `config.json` | Deteksi kontur kuadrilateral, koreksi perspektif 250×350, HOG pojok + HOG kartu penuh + rasio merah HSV, Linear SVM |
| Gestur RPS (3 kelas) | YOLO | `models/yolo/rps_best.pt`, `config.json` | *Fine-tuning* dari model *pretrained* umum `yolo11n.pt` (COCO) |
| Kartu Remi (52 kelas) | YOLO | `models/yolo/cards_best.pt`, `config.json` | *Fine-tuning* dari model *pretrained* umum `yolo11n.pt` (COCO) |

## Cara Instalasi dan Menjalankan Program

Pastikan `uv` sudah terpasang, lalu jalankan perintah berikut dari direktori utama repositori:

1. Pasang seluruh dependensi sesuai `pyproject.toml` dan `uv.lock`:
   ```bash
   uv sync
   ```
2. Jalankan aplikasi GUI utama:
   ```bash
   uv run objrec-gui
   ```

Pada jendela aplikasi, gunakan tab **Image** untuk memuat citra, memilih permasalahan dan metode, lalu menekan **Run Recognition** untuk melihat prediksi, tahapan pemrosesan antara, dan waktu pemrosesan. Gunakan tab **Camera (real-time)** untuk memilih indeks kamera dan menjalankan deteksi YOLOv11n secara langsung pada gestur tangan maupun kartu remi.

## Struktur Direktori

- `src/objrec/`: kode sumber paket (`common/`, `classic/rps/`, `classic/cards/`, `yolo/`, `evaluation/`, `realtime/`, `gui/`).
- `models/`: bobot model terlatih dan konfigurasi inferensi.
- `results/`: hasil evaluasi metrik (`summary.csv`, *confusion matrix*, mAP YOLO, dan sampel prediksi).
- `doc/figures/realtime/`: tangkapan layar pengujian *real-time* mandiri melalui *webcam*.
- `tests/`: pengujian otomatis unit, integrasi, dan *end-to-end*.
