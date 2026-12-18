# Tubes4-IF4073-Pemrosesan-Citra-Digital

Aplikasi pengenalan objek untuk dua permasalahan, masing-masing diselesaikan dengan metode klasik dan YOLO:

- **Rock-paper-scissors**: mengenali gestur batu, gunting, kertas (3 kelas).
- **Playing cards**: mengenali kartu remi (52 kelas).

## Dependensi

- Python 3.14 (dipasang otomatis oleh uv dari `.python-version`)
- [uv](https://docs.astral.sh/uv/) sebagai package manager
- Library utama (versi persis ada di `uv.lock`): opencv-python 5.1, numpy 2.5, scikit-image 0.26,
  scikit-learn 1.9, matplotlib 3.11, ultralytics 8.4, torch 2.14.1 + torchvision 0.29.1 (CUDA 12.6),
  PySide6 6.12 (GUI), pygrabber 0.2 (khusus Windows, membaca nama kamera DirectShow)
- GPU opsional. torch CUDA 12.6 butuh driver NVIDIA >= 560; tanpa GPU semua tetap jalan di CPU.

Model yang dipakai (sudah ada di repo, tidak perlu training ulang):

| Berkas | Isi |
|---|---|
| `models/classic/rps_classic.joblib` | Metode klasik RPS: detektor HOG + SVM linear, re-ranker SVM RBF, flip TTA |
| `models/yolo/rps_best.pt` | YOLO26s (pretrained COCO) hasil fine-tuning pada train set RPS |
| `models/classic/cards_classic.joblib` | Metode klasik Cards: deteksi kontur + warp 200x300 (dengan refine), fitur dua pojok (HOG + biner + warna), SVM RBF terpisah untuk Rank (13) & Suit (4), fusi pojok berbobot kualitas |
| `models/yolo/cards_occ_best.pt` | YOLO11s (pretrained COCO) hasil fine-tuning pada train set Cards yang diaugmentasi: tengah kartu ditutup atau ditukar dengan kartu kelas lain, supaya model membaca indeks pojok (dipakai GUI & evaluasi) |
| `models/yolo/cards_best.pt` | YOLO11s versi pertama tanpa augmentasi tengah kartu (pembanding; akurasi valid turun ke 0.321 bila tengah kartu ditutup) |

## Instalasi

```bash
uv sync
```

Dataset diletakkan di `data/` dengan struktur berikut (ekstrak `IF4073-Tugas4-Dataset.zip`):

```text
data/
├── rock-paper-scissors/
│   ├── data.yaml
│   └── {train,valid,test}/{images,labels}/
└── playing-cards/
    ├── data.yaml
    └── {train,valid,test}/{images,labels}/
```

## Menjalankan

### GUI

```bash
uv run main.py
```

- **Permasalahan**: Batu-Gunting-Kertas atau Kartu Remi.
- **Metode**: Klasik, YOLO, atau Bandingkan (keduanya berdampingan). Tiap panel menampilkan bbox, label,
  confidence, dan waktu inferensi; metode klasik juga menampilkan tahapan pemrosesannya (klik untuk memperbesar).
- **Input foto**: tombol *Buka foto* / *Buka folder*, seret & lepas ke jendela, atau tempel gambar (Ctrl+V).
  Tombol ◀ ▶ (atau ← →) menelusuri foto lain di folder yang sama. Untuk foto dari dataset/`test_images`,
  label aslinya ditampilkan dan permasalahan dipilih otomatis sesuai folder.
- **Input kamera**: pilih kamera dari dropdown (nama perangkat; kamera fisik dipilih lebih dulu daripada virtual cam
  seperti OBS/Elgato). Kamera bisa diganti saat menyala lewat dropdown atau tombol `C`; ⟳ memindai ulang
  (mis. setelah mencolok webcam USB). *Tampilan cermin* hanya membalik tampilan (model tetap menerima citra asli).
  *Ambil foto* (Spasi) membekukan frame lalu menganalisisnya seperti foto biasa.
- Slider *Ambang confidence YOLO* menyaring deteksi YOLO tanpa inferensi ulang.
  *Simpan hasil* (Ctrl+S) menyimpan citra beranotasi (default ke `results/gui/`).
- Model dimuat di latar saat aplikasi dibuka; klasik & YOLO berjalan di thread terpisah sehingga GUI tetap responsif.

### Evaluasi test set

Menghitung accuracy, macro F1, confusion matrix, waktu per citra, dan mAP50 / mAP50-95 (YOLO).
Hasil disimpan ke `results/<task>/<metode>/`.
Dengan `<task>` berupa `rps` atau `cards`.

```bash
uv run scripts/evaluate.py --task <task> --method all            # klasik + YOLO
uv run scripts/evaluate.py --task <task> --method classic
uv run scripts/evaluate.py --task <task> --method yolo --device 0    # YOLO di GPU
uv run scripts/evaluate.py --task <task> --method yolo --device cpu  # YOLO di CPU
```

### Real-time webcam (bonus)

```bash
uv run python -m src.yolo.realtime --task <task>
uv run python -m src.yolo.realtime --task <task> --record results/<task>/realtime.mp4   # sambil merekam
```

Tekan `q` atau `Esc` untuk keluar. Opsi lain: `--camera 1` (kamera lain), `--conf 0.25`.

### Training ulang (opsional)

Hanya train set yang dipakai untuk melatih; valid set untuk memilih parameter/checkpoint.

```bash
uv run scripts/train_classic_rps.py                          # detektor + re-ranker, ~25 menit di CPU (hasil identik dengan model di repo)
uv run scripts/train_classic_rps.py --reuse-detector         # re-ranker saja, detektor dari model yang ada (~8 menit)
uv run scripts/train_classic_cards.py                        # deteksi + warp + SVM RBF Rank & Suit cards, ~18 menit di CPU (default = konfigurasi final)
uv run scripts/train_yolo.py --task rps --model yolo26s.pt   # ~42 menit di RTX 3050 Ti (100 epoch)
uv run scripts/train_yolo.py --task rps --model models/yolo/rps_best.pt --out none   # lanjut dari bobot yang ada
uv run scripts/make_cards_occ.py                             # dataset augmentasi tengah kartu ke data/playing-cards-occ/ (~12 menit, ~2.6 GB, tidak di-git)
uv run scripts/train_yolo.py --task cards --data data/playing-cards-occ/data.yaml --epochs 30 --name cards_occ --out models/yolo/cards_occ_best.pt --set optimizer=AdamW lr0=0.000179   # ~70 menit di RTX 3050 Ti
```

Bobot pretrained (`yolo26s.pt`, `yolo11s.pt`, dst.) diunduh otomatis ke `models/yolo/pretrained/`.

Hyperparameter tuning (semua dinilai di valid set):

```bash
uv run scripts/tune_classic_rps.py --jobs 8   # grid re-ranker klasik, hasil di results/rps/classic/
uv run scripts/tune_classic_rps.py --gamma-study   # gamma RBF re-ranker (3 seed), hasil di results/rps/classic/tuning_reranker_gamma.csv
uv run scripts/tune_classic_cards_det.py --jobs 4   # grid deteksi klasik cards, hasil di results/cards/classic/tuning_det.csv
uv run scripts/tune_classic_cards_clf.py --stage {fusion,grid,det,aug}   # fusi pojok, SVM, deteksi, augmentasi cards
uv run scripts/tune_yolo_rps.py               # 5 varian YOLO (~5 jam), hasil di results/rps/yolo/tuning.csv
uv run scripts/tune_yolo_cards.py                   # varian YOLO Cards, hasil di results/cards/yolo/tuning.csv
```

## Hasil (test set)

| Permasalahan | Metode | Accuracy | Macro F1 | mAP50 | mAP50-95 | Waktu/citra |
|---|---|---|---|---|---|---|
| Rock-paper-scissors | Klasik (CPU) | 0.797 | 0.796 | - | - | ~646 ms |
| Rock-paper-scissors | YOLO26s (GPU / CPU) | 0.928 | 0.934 | 0.906 | 0.628 | ~30 ms / ~113 ms |
| Playing-cards | Klasik (CPU) | 0.883 | 0.910 | - | - | ~70 ms |
| Playing-cards | YOLO11s (GPU / CPU) | 1.000 | 1.000 | 1.000 | 1.000 | ~24 ms / ~138 ms |

Detail: [results/rps/ringkasan.md](results/rps/ringkasan.md), tuning klasik Cards di
[results/cards/classic/eksperimen_valid.md](results/cards/classic/eksperimen_valid.md).

## Struktur folder

```text
Tubes 4/
├── main.py                       # entry point GUI
├── pyproject.toml, uv.lock
├── src/
│   ├── config.py                 # path dataset/model, daftar kelas
│   ├── common/
│   │   ├── dataset.py            # baca split train/valid/test + label YOLO
│   │   ├── metrics.py            # accuracy, macro F1, confusion matrix
│   │   └── visualization.py      # gambar bbox, plot confusion matrix
│   ├── classic/
│   │   ├── rps/
│   │   │   ├── segmentation.py   # mask kulit YCrCb
│   │   │   ├── features.py       # HOG, fitur kulit, fitur kandidat
│   │   │   ├── detector.py       # sliding window HOG + SVM linear
│   │   │   └── recognizer.py     # pipeline lengkap: kandidat -> re-ranker SVM RBF
│   │   └── cards/
│   │       ├── card_detection.py # deteksi kontur kartu + warp 200x300
│   │       ├── features.py       # segmentasi rank/suit, HOG + biner + warna
│   │       └── recognizer.py     # klasifikasi terpisah Rank (13) & Suit (4)
│   ├── yolo/
│   │   ├── detector.py           # inferensi YOLO (bbox, label, confidence)
│   │   └── realtime.py           # webcam (bonus)
│   └── gui/
│       ├── main_window.py        # jendela utama: sidebar, input foto/kamera, simpan hasil
│       ├── image_panel.py        # tampilan citra + overlay bbox, panel hasil, tahapan klasik
│       ├── predictor.py          # muat model & seragamkan keluaran klasik / YOLO
│       ├── workers.py            # thread kamera & inferensi
│       └── style.py              # tema gelap
├── scripts/
│   ├── train_classic_rps.py
│   ├── train_classic_cards.py
│   ├── train_yolo.py
│   ├── make_cards_occ.py         # augmentasi tengah kartu (tutup/tukar) untuk YOLO Cards
│   ├── tune_classic_rps.py
│   ├── tune_classic_cards_det.py
│   ├── tune_classic_cards_clf.py
│   ├── tune_yolo_rps.py
│   ├── tune_yolo_cards.py
│   └── evaluate.py
├── data/                         # dataset
├── models/                       # model terlatih (classic/, yolo/)
├── results/                      # metrik, confusion matrix, contoh prediksi, log training
├── test_images/{rps,cards}/      # citra tambahan untuk pengujian mandiri
└── docs/                         # laporan
```
