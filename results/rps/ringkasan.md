# Ringkasan hasil rock-paper-scissors (test set, 69 citra)

Perangkat: laptop RTX 3050 Ti 4 GB, Python 3.14, torch 2.14.1+cu126.
Waktu = preprocessing + inferensi per citra, tanpa pemuatan model (rata-rata 69 citra, setelah warmup).

| Metode | Accuracy | Macro F1 | Tidak terdeteksi | Waktu/citra |
|---|---|---|---|---|
| Klasik (HOG + SVM linear -> re-ranker SVM RBF), CPU | 0.797 | 0.796 | 0 | ~598 ms |
| YOLO11s fine-tuned, GPU | 0.928 | 0.935 | 1 | ~30 ms |
| YOLO11s fine-tuned, CPU | sama | sama | sama | ~113 ms |

YOLO (deteksi, prosedur val Ultralytics di test set): mAP50 = 0.901, mAP50-95 = 0.611.
Parameter inferensi YOLO: conf = 0.05 (dipilih pada valid set, nilai terkecil dengan accuracy top-1 tertinggi), IoU NMS = 0.7.

## Confusion matrix (baris = GT, kolom = prediksi: paper, rock, scissors, tidak terdeteksi)

Klasik:
```
paper     17  4  2  0
rock       1 20  2  0
scissors   4  1 18  0
```

YOLO:
```
paper     21  2  0  0
rock       1 22  0  0
scissors   1  0 21  1
```

## Catatan analisis
- Dua citra test tampaknya salah anotasi dan membuat kedua metode salah:
  `test_00059.jpg` (gambar ikan badut tanpa tangan, label scissors) dan
  `test_00012.jpg` (kepalan tangan, label paper).
- 8 dari 14 kesalahan klasik terjadi karena lokalisasi meleset (IoU jendela terpilih vs bbox GT < 0.3):
  jendela jatuh di wajah, tanaman, atau sebagian tangan. 6 sisanya lokalisasinya kena tetapi gestur salah.
  Di valid set, jika tangan terlokalisasi benar (IoU >= 0.5), klasifikasi gestur ~95% benar.
- Pose yang jarang terlihat pada sampel train (telapak terbuka tegak, gunting tegak menghadap kamera)
  muncul di contoh salah kedua metode; sebagian besar contoh train berupa tangan menyamping.

Berkas: `classic/` dan `yolo/` berisi metrics.json, confusion_matrix.png, predictions.csv,
contoh_benar/ (6 contoh), contoh_salah/ (semua prediksi salah).
Waktu YOLO di CPU: `uv run scripts/evaluate.py --task rps --method yolo --device cpu`.
