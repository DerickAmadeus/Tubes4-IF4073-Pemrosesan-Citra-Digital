# Pengenalan Objek: Batu-Gunting-Kertas dan Kartu Remi

Ahmad Evander Ruizhi Xavier (18223064) 
Derick Amadeus Budiono (18223090).

## Deskripsi program

Program ini mengenali objek pada citra dan aliran kamera untuk dua permasalahan. Setiap permasalahan
diselesaikan dengan dua metode yang bisa dibandingkan berdampingan:

| Permasalahan | Kelas | Metode klasik | Metode deep learning |
|---|---|---|---|
| Batu-gunting-kertas | 3 (paper, rock, scissors) | Detektor tangan *sliding window* HOG + SVM linear, re-ranker SVM RBF | YOLO26s hasil *fine-tuning* |
| Kartu remi | 52 (A–K × ♣♦♥♠) | Deteksi kontur kartu + warp perspektif, fitur dua pojok (HOG + biner + warna), SVM RBF untuk rank dan suit | YOLO11s hasil *fine-tuning* dengan augmentasi tengah kartu |

Program terdiri atas:

- **GUI** (`main.py`): menerima input foto atau kamera, lalu menampilkan *bounding box*, label, *confidence*,
  waktu inferensi, dan tahapan pemrosesan metode klasik.
- **Skrip evaluasi** (`scripts/evaluate.py`): menghitung accuracy, macro F1, confusion matrix, waktu per citra,
  serta mAP50 dan mAP50-95 (YOLO) pada test set.
- **Deteksi real-time** (`src/yolo/realtime.py`): menjalankan YOLO pada webcam (bonus).
- **Skrip pelatihan dan tuning** (`scripts/`): melatih ulang semua model dari train set.

## Dependensi

### Environment yang digunakan

- **Python 3.14.** Versinya ditetapkan di `.python-version`, dan uv memasangnya otomatis.
- **[uv](https://docs.astral.sh/uv/)** sebagai *package manager*. Program diuji dengan uv 0.10.4.
- **`pyproject.toml`** mendaftarkan dependensi langsung. **`uv.lock`** mengunci versi persis seluruh paket,
  termasuk dependensi tidak langsung, sehingga `uv sync` membangun ulang lingkungan yang sama.
- **GPU opsional.** torch dipasang dengan dukungan CUDA 12.6 (driver NVIDIA ≥ 560) di Windows dan Linux,
  dan dari PyPI biasa di macOS. Tanpa GPU, semua bagian program tetap berjalan di CPU.

### Library

| Library | Versi (`uv.lock`) | Kegunaan |
|---|---|---|
| opencv-python | 5.1.0.95 | Baca citra dan kamera, pra-pemrosesan, kontur, warp perspektif |
| numpy | 2.5.5 | Operasi array |
| scikit-image | 0.26.0 | Fitur HOG |
| scikit-learn | 1.9.1 | SVM linear/RBF, PCA, metrik (dibatasi < 1.11 karena `SVC(probability=True)` dihapus di 1.11) |
| matplotlib | 3.11.2 | Plot confusion matrix |
| ultralytics | 8.4.231 | Pelatihan dan inferensi YOLO |
| torch / torchvision | 2.14.1 / 0.29.1 (CUDA 12.6) | Backend YOLO |
| pyside6-essentials | 6.12.1 | GUI |
| pygrabber | 0.2 | Membaca nama kamera DirectShow (khusus Windows) |

### Model

Semua model terlatih sudah ada di repo, jadi program bisa langsung dijalankan tanpa pelatihan ulang.

| Berkas | Isi |
|---|---|
| `models/classic/rps_classic.joblib` | Metode klasik batu-gunting-kertas: detektor HOG + SVM linear, re-ranker SVM RBF, flip TTA |
| `models/yolo/rps_best.pt` | YOLO26s (pretrained COCO) hasil *fine-tuning* pada train set batu-gunting-kertas |
| `models/classic/cards_classic.joblib` | Metode klasik kartu: deteksi kontur + warp 200×300, fitur dua pojok, SVM RBF terpisah untuk rank (13) dan suit (4), fusi pojok berbobot kualitas |
| `models/yolo/cards_occ_best.pt` | YOLO11s (pretrained COCO) hasil *fine-tuning* pada train set kartu yang tengahnya ditutup atau ditukar, supaya model membaca indeks pojok. Dipakai GUI dan evaluasi. |
| `models/yolo/cards_best.pt` | YOLO11s versi pertama tanpa augmentasi tengah kartu, disimpan sebagai pembanding |

Bobot pretrained COCO (`yolo11s.pt`, `yolo26s.pt`, dan lainnya) hanya diperlukan untuk pelatihan ulang.
Bobot ini diunduh otomatis ke `models/yolo/pretrained/`.

### Dataset

Dataset resmi sudah disertakan di repo dan hanya diperlukan untuk evaluasi dan pelatihan, bukan untuk GUI.
Bila folder `data/` kosong, ekstrak `IF4073-Tugas4-Dataset.zip` ke `data/` dengan struktur berikut:

```text
data/
├── rock-paper-scissors/
│   ├── data.yaml
│   └── {train,valid,test}/{images,labels}/
└── playing-cards/
    ├── data.yaml
    └── {train,valid,test}/{images,labels}/
```

## Cara menjalankan

### 1. Instalasi

1. Pasang uv bila belum ada:

   ```bash
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Masuk ke folder proyek, lalu pasang semua dependensi:

   ```bash
   uv sync
   ```

   Perintah ini memasang Python 3.14 bila belum ada, membuat virtual environment `.venv/`, lalu memasang
   versi persis dari `uv.lock`. Pemasangan pertama mengunduh torch CUDA yang berukuran beberapa GB.

3. Untuk evaluasi atau pelatihan, pastikan dataset ada di `data/` seperti pada bagian Dataset.

Semua perintah berikut dijalankan dari folder proyek dengan `uv run`, tanpa perlu mengaktifkan `.venv`.

### 2. GUI

```bash
uv run main.py
```

- **Permasalahan:** Batu-Gunting-Kertas atau Kartu Remi.
- **Metode:** Klasik, YOLO, atau Bandingkan (keduanya berdampingan). Tahapan metode klasik bisa diklik untuk
  diperbesar.
- **Input foto:** tombol *Buka foto* / *Buka folder*, seret dan lepas ke jendela, atau tempel gambar (Ctrl+V).
  Tombol ◀ ▶ (atau ← →) menelusuri foto lain di folder yang sama. Untuk foto dari dataset atau `test_images/`,
  label aslinya ikut ditampilkan dan permasalahan dipilih otomatis.
- **Input kamera:** pilih kamera dari dropdown, atau ganti saat menyala dengan tombol `C`. Tombol ⟳ memindai
  ulang kamera. *Tampilan cermin* hanya membalik tampilan, sedangkan model tetap menerima citra asli.
  *Ambil foto* (Spasi) membekukan frame lalu menganalisisnya seperti foto.
- Slider *Ambang confidence YOLO* menyaring deteksi tanpa inferensi ulang. *Simpan hasil* (Ctrl+S) menyimpan
  citra beranotasi ke `results/gui/`.

### 3. Evaluasi test set

`<task>` diisi `rps` atau `cards`. Hasil disimpan ke `results/<task>/<metode>/`.

```bash
uv run scripts/evaluate.py --task <task> --method all                # klasik + YOLO
uv run scripts/evaluate.py --task <task> --method classic
uv run scripts/evaluate.py --task <task> --method yolo --device 0    # YOLO di GPU
uv run scripts/evaluate.py --task <task> --method yolo --device cpu  # YOLO di CPU
```

### 4. Deteksi real-time dengan webcam (bonus)

```bash
uv run python -m src.yolo.realtime --task <task>
uv run python -m src.yolo.realtime --task <task> --record results/<task>/realtime.mp4   # sambil merekam
```

Tekan `q` atau `Esc` untuk keluar. Opsi lain: `--camera 1` untuk kamera lain dan `--conf 0.25` untuk ambang
confidence.

### 5. Pelatihan ulang dan tuning (opsional)

Hanya train set yang dipakai untuk melatih. Valid set dipakai untuk memilih parameter dan checkpoint, sedangkan
test set hanya dipakai pada evaluasi akhir. Waktu di bawah diukur pada CPU laptop dan GPU RTX 3050 Ti 4 GB.

```bash
# metode klasik
uv run scripts/train_classic_rps.py                    # detektor + re-ranker, ~25 menit di CPU
uv run scripts/train_classic_rps.py --reuse-detector   # re-ranker saja, detektor dari model yang ada (~8 menit)
uv run scripts/train_classic_cards.py                  # deteksi + warp + SVM rank & suit, ~18 menit di CPU

# YOLO batu-gunting-kertas
uv run scripts/train_yolo.py --task rps --model yolo26s.pt   # 100 epoch, ~42 menit di GPU

# YOLO kartu: buat dataset augmentasi tengah kartu (~12 menit, ~2,6 GB, tidak di-git), lalu latih (~70 menit di GPU)
uv run scripts/make_cards_occ.py
uv run scripts/train_yolo.py --task cards --data data/playing-cards-occ/data.yaml --epochs 30 --name cards_occ --out models/yolo/cards_occ_best.pt --set optimizer=AdamW lr0=0.000179
```

Tuning hyperparameter, semuanya dinilai pada valid set:

```bash
uv run scripts/tune_classic_rps.py --jobs 8                 # grid re-ranker klasik
uv run scripts/tune_classic_rps.py --gamma-study            # gamma RBF re-ranker (3 seed)
uv run scripts/tune_classic_cards_det.py --jobs 4           # grid deteksi kartu klasik
uv run scripts/tune_classic_cards_clf.py --stage <stage>    # <stage>: fusion, grid, aug, refine, det
uv run scripts/tune_yolo_rps.py                             # 7 varian YOLO batu-gunting-kertas (~5 jam di GPU)
uv run scripts/tune_yolo_cards.py                           # varian YOLO kartu (tidak dijalankan: model dasar sudah 1,000 di valid set)
```

Hasil tuning tersimpan di `results/<task>/<metode>/`.

## Hasil pada test set

| Permasalahan | Metode | Accuracy | Macro F1 | mAP50 | mAP50-95 | Waktu/citra |
|---|---|---|---|---|---|---|
| Batu-gunting-kertas (69 citra) | Klasik (CPU) | 0,797 | 0,796 | - | - | ~646 ms |
| Batu-gunting-kertas (69 citra) | YOLO26s (GPU / CPU) | 0,928 | 0,934 | 0,906 | 0,628 | ~30 ms / ~113 ms |
| Kartu remi (520 citra) | Klasik (CPU) | 0,883 | 0,910 | - | - | ~70 ms |
| Kartu remi (520 citra) | YOLO11s (GPU / CPU) | 1,000 | 1,000 | 1,000 | 1,000 | ~24 ms / ~138 ms |

Rincian: [results/rps/ringkasan.md](results/rps/ringkasan.md) dan
[results/cards/classic/eksperimen_valid.md](results/cards/classic/eksperimen_valid.md).

## Struktur folder

```text
Tubes 4/
├── main.py                       # entry point GUI
├── pyproject.toml, uv.lock       # dependensi dan versi terkunci
├── .python-version               # versi Python (3.14)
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
│   │       └── recognizer.py     # klasifikasi terpisah rank (13) dan suit (4)
│   ├── yolo/
│   │   ├── detector.py           # inferensi YOLO (bbox, label, confidence)
│   │   └── realtime.py           # webcam (bonus)
│   └── gui/
│       ├── main_window.py        # jendela utama: sidebar, input foto/kamera, simpan hasil
│       ├── image_panel.py        # tampilan citra + overlay bbox, panel hasil, tahapan klasik
│       ├── predictor.py          # muat model, seragamkan keluaran klasik dan YOLO
│       ├── workers.py            # thread kamera dan inferensi
│       └── style.py              # tema gelap
├── scripts/
│   ├── evaluate.py               # evaluasi test set
│   ├── train_classic_rps.py
│   ├── train_classic_cards.py
│   ├── train_yolo.py
│   ├── make_cards_occ.py         # augmentasi tengah kartu (tutup/tukar) untuk YOLO kartu
│   ├── tune_classic_rps.py
│   ├── tune_classic_cards_det.py
│   ├── tune_classic_cards_clf.py
│   ├── tune_yolo_rps.py
│   └── tune_yolo_cards.py
├── data/                         # dataset resmi (rock-paper-scissors/, playing-cards/)
├── models/                       # model terlatih (classic/, yolo/)
├── results/                      # metrik, confusion matrix, contoh prediksi
├── test_images/                  # contoh citra untuk dicoba di GUI
└── docs/                         # laporan
```
