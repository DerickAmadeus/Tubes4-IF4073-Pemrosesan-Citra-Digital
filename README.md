# Tubes4-IF4073-Pemrosesan-Citra-Digital

```Text
Tubes 4/
├── main.py                     # entry point GUI (uv run main.py)
├── .gitignore
├── README.md                   # (sudah ada sebelumnya)
│
├── src/
│   ├── config.py               # path dataset/model, daftar kelas, threshold
│   ├── common/
│   │   ├── dataset.py          # baca split train/valid/test + label YOLO
│   │   ├── metrics.py          # accuracy, macro F1, confusion matrix
│   │   └── visualization.py    # gambar bbox, plot confusion matrix
│   ├── classic/
│   │   ├── rps/
│   │   │   ├── segmentation.py # pisahkan tangan dari latar belakang
│   │   │   ├── features.py     # ekstraksi fitur (HOG/LBP/dll)
│   │   │   └── recognizer.py   # preprocess → fitur → klasifikasi
│   │   └── cards/
│   │       ├── card_detection.py # deteksi kontur + koreksi perspektif
│   │       ├── features.py     # crop sudut rank/suit, template/fitur
│   │       └── recognizer.py   # prediksi 1 dari 52 kelas
│   ├── yolo/
│   │   ├── detector.py         # inferensi YOLO (bbox, label, confidence)
│   │   └── realtime.py         # webcam (bonus)
│   └── gui/
│       ├── main_window.py      # pilih permasalahan + metode, tampilkan hasil & waktu
│       ├── image_panel.py      # panel citra masukan & hasil antara
│       └── webcam_window.py    # tampilan real-time
│
├── scripts/
│   ├── train_classic_rps.py
│   ├── train_classic_cards.py
│   ├── train_yolo.py
│   └── evaluate.py             # evaluasi di test set: metrik, waktu, mAP
│
├── data/                       # ekstrak IF4073-Tugas4-Dataset.zip di sini
├── models/{classic,yolo}/      # classifier, template, dan best.pt
├── results/                    # confusion matrix, contoh benar/salah, tabel
├── test_images/{rps,cards}/    # citra tambahan yang dicari sendiri
└── docs/                       # laporan
```