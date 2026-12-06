# Tests

Direktori pengujian terotomatisasi untuk memverifikasi modul pengolahan citra, recognizer, dan pipeline deteksi. (Folder `test/` di root repositori khusus untuk citra/video uji tambahan.)

## Struktur

- `unit/` — pengujian modul individual tanpa memerlukan artefak model terlatih:
  - `test_dataset.py`: pembacaan `data.yaml`, jumlah sampel tiap split (`rps` & `cards`), dan konversi `yolo_to_xyxy`.
  - `test_rps_preprocessing.py`: pemuatan Haar cascade Viola-Jones, segmentasi kulit, penghapusan wajah, dan ekstraksi ROI tangan.
  - `test_rps_features.py`: ekstraksi fitur HOG + fitur bentuk serta stabilitas pada mask kosong.
- `integration/` — pengujian kontrak recognizer dengan artefak model di `models/` dan pengukuran waktu `timed_predict`:
  - `test_rps_classic_recognizer.py`: inferensi `RpsClassicRecognizer` dan kelengkapan `intermediates`.
  - `test_yolo_recognizer.py`: inferensi `YoloRecognizer` (`rps` & `cards`), daftar `boxes`, dan seleksi top-1 confidence.
  - `test_realtime_detector.py`: pemrosesan frame `RealtimeDetector` (perpindahan mode `rps` ↔ `cards`) dan inisialisasi `CameraWorker` PySide6.
- `e2e/` — pengujian alur menyeluruh lintas modul:
  - `test_pipeline_e2e.py`: verifikasi berantai dataset → Klasik RPS → YOLO RPS → YOLO Cards → Real-Time.

## Cara Menjalankan

Jalankan dari direktori root proyek (`IF4073-Tugas4-Object-Recognition/`):

```bash
# Unit test
uv run python tests/unit/test_dataset.py
uv run python tests/unit/test_rps_preprocessing.py
uv run python tests/unit/test_rps_features.py

# Integration test (otomatis melewati komponen yang modelnya belum tersedia)
uv run python tests/integration/test_rps_classic_recognizer.py
uv run python tests/integration/test_yolo_recognizer.py
uv run python tests/integration/test_realtime_detector.py

# End-to-end test
uv run python tests/e2e/test_pipeline_e2e.py
```
