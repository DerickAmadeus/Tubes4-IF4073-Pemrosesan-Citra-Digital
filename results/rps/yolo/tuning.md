# Tuning YOLO RPS (valid set)

Semua varian dilatih di train set dengan seed 0, `fliplr=0.5`, pretrained COCO, lalu dinilai pada valid set (138 citra).
Akurasi = top-1 (deteksi dengan confidence tertinggi), conf threshold dipilih pada valid set (semua varian: 0.05).
Skrip: `scripts/tune_yolo_rps.py`, data mentah: `tuning.csv`.

| Varian | Perubahan dari baseline | Batch | Valid acc | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| baseline (v1) | YOLO11s, imgsz 640, 100 epoch | 8 | 0.978 | 0.984 | 0.703 |
| s_832 | imgsz 832 | 4 | 0.964 | 0.987 | 0.694 |
| m_640 | YOLO11m | 4 | 0.986 | 0.995 | 0.681 |
| **26s_640 (v2)** | **YOLO26s** | 8 | **0.978** | **0.999** | **0.718** |
| s_640_e150 | 150 epoch, patience 40 | 8 | 0.986 | 0.987 | 0.698 |
| s_640_aug | degrees 10, mixup 0.1, scale 0.6 | 8 | 0.993 | 0.997 | 0.693 |
| 26s_ft_best (putaran 2) | lanjut dari model v2, resep sama (100 epoch) | 8 | 0.986 | 0.999 | 0.718 |
| 26s_aug_e150 (putaran 2) | YOLO26s + augmentasi s_640_aug + 150 epoch | 8 | 0.986 | 0.998 | 0.715 |

Batch 4 untuk imgsz 832 dan YOLO11m karena VRAM 4 GB tidak cukup untuk batch 8.

Kriteria pemilihan: accuracy valid sudah di batas atas (selisih antarvarian 1-2 citra, 1 citra = 0.7%),
sehingga mAP50-95 dipakai sebagai pembeda utama karena lebih sensitif terhadap kualitas lokalisasi.
YOLO26s satu-satunya varian yang menaikkan mAP50 dan mAP50-95 tanpa menurunkan accuracy, sehingga dipilih sebagai model final.
Model lebih besar (YOLO11m) dan resolusi lebih tinggi (832) tidak membantu pada dataset sekecil ini.

Putaran 2 (train ulang dari yang sudah bagus): melanjutkan training dari model v2 dan menggabungkan YOLO26s dengan
augmentasi + 150 epoch. Keduanya seri dengan v2 (mAP50-95 0.718 dan 0.715 vs 0.7185; accuracy +1 citra = noise).
Dengan kriteria yang sama (mAP50-95), v2 tetap dipakai. Fine-tune lanjutan sempat crash di batch 8 saat training klasik
berjalan paralel dan otomatis diulang di batch 4 (valid 0.971 / 0.694, `26s_ft_best_b4`); angka di tabel dari ulangan batch 8
pada sistem idle. Run 26s_aug_e150 mencapai checkpoint terbaik di epoch terakhir.

Training model final: 100 epoch (~42 menit di RTX 3050 Ti), checkpoint terbaik epoch 95.
Kurva dan log: `training/`.

Contoh salah model final di valid (3 dari 138): `valid_00050` (tampaknya salah anotasi: tangan datar berlabel rock),
`valid_00002` (paper dengan jari terbuka lebar terbaca scissors), `valid_00118` (scissors horizontal terbaca rock).
Tidak ada pola sistematis, sehingga tidak ada perbaikan lanjutan untuk YOLO.
