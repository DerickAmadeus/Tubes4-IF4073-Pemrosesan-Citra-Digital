# Ringkasan hasil rock-paper-scissors (test set, 69 citra)

Perangkat: laptop RTX 3050 Ti 4 GB, Python 3.14, torch 2.14.1+cu126.
Waktu = preprocessing + inferensi per citra, tanpa pemuatan model (rata-rata 69 citra, setelah warmup).
Model final (v2) dipilih hanya dari valid set; test set dievaluasi sekali setelah pemilihan selesai.

| Metode | Accuracy | Macro F1 | Tidak terdeteksi | Waktu/citra |
|---|---|---|---|---|
| Klasik (HOG + SVM linear -> re-ranker SVM RBF + flip TTA), CPU | 0.797 | 0.796 | 0 | ~646 ms |
| YOLO26s fine-tuned, GPU | 0.928 | 0.934 | 1 | ~30 ms |
| YOLO26s fine-tuned, CPU | sama | sama | sama | ~113 ms |

YOLO (deteksi, prosedur val Ultralytics di test set): mAP50 = 0.906, mAP50-95 = 0.628.
Parameter inferensi YOLO: conf = 0.05 (dipilih pada valid set, nilai terkecil dengan accuracy top-1 tertinggi), IoU NMS = 0.7.

## Confusion matrix (baris = GT, kolom = prediksi: paper, rock, scissors, tidak terdeteksi)

Klasik:
```
paper     20  2  1  0
rock       1 19  3  0
scissors   2  5 16  0
```

YOLO:
```
paper     22  1  0  0
rock       1 21  1  0
scissors   1  0 21  1
```

## Perbandingan v1 -> v2 (hasil hyperparameter tuning di valid set)

| Metode | Perubahan | Valid acc | Test acc | Test F1 | Waktu |
|---|---|---|---|---|---|
| Klasik v1 | re-ranker top-30, PCA 256 | 0.775 (rata-rata 3 seed) | 0.797 | 0.796 | ~598 ms |
| Klasik v2 | top-50, PCA 128, flip TTA | 0.829 (rata-rata 3 seed), 0.812 model final | 0.797 | 0.796 | ~646 ms |
| YOLO v1 | YOLO11s, 100 epoch | 0.978 (mAP50-95 0.703) | 0.928 | 0.935 | ~30 ms |
| YOLO v2 | YOLO26s, 100 epoch | 0.978 (mAP50-95 0.718) | 0.928 | 0.934 | ~30 ms |

YOLO v2 di test: mAP50 0.901 -> 0.906, mAP50-95 0.611 -> 0.628.

Kenaikan di valid tidak terlihat pada akurasi test. Satu citra test = 1.45%, dan perubahannya saling meniadakan:
klasik v2 memperbaiki 3 citra (00001, 00003, 00005) tetapi salah di 3 citra lain (00025, 00059, 00061);
YOLO v2 memperbaiki 00009 tetapi salah di 00040. Model v2 tetap dipakai karena pemilihan dilakukan di valid set;
mengganti model berdasarkan hasil test akan membuat test set ikut dipakai untuk seleksi.
Detail tuning: `classic/eksperimen_valid.md` dan `yolo/tuning.md`.

## Catatan analisis
- Dua citra test tampaknya salah anotasi:
  `test_00059.jpg` (gambar ikan badut tanpa tangan, label scissors) dan
  `test_00012.jpg` (kepalan tangan, label paper). Kedua metode salah di `test_00012`.
  Pada `test_00059` YOLO v2 tidak mendeteksi tangan (perilaku yang benar untuk citra tanpa tangan,
  tetapi tetap dihitung salah), sedangkan klasik selalu memilih satu jendela sehingga memprediksi rock.
- 8 dari 14 kesalahan klasik terjadi karena lokalisasi meleset (IoU jendela terpilih vs bbox GT < 0.3):
  jendela jatuh di wajah, tanaman, atau sebagian tangan. 6 sisanya lokalisasinya kena tetapi gestur salah.
  Di valid set, jika tangan terlokalisasi benar (IoU >= 0.5), klasifikasi gestur ~95% benar.
- Kesalahan klasik terbanyak: scissors -> rock (5, termasuk 00059). Dua jari yang rapat atau terpotong membuat HOG-nya mirip kepalan.
- Pose yang jarang terlihat pada sampel train (telapak terbuka tegak, gunting tegak menghadap kamera)
  muncul di contoh salah kedua metode; sebagian besar contoh train berupa tangan menyamping.
- Flip TTA menggandakan biaya re-ranker sehingga klasik ~8% lebih lambat dari v1.

Berkas: `classic/` dan `yolo/` berisi metrics.json, confusion_matrix.png, predictions.csv,
contoh_benar/ (6 contoh), contoh_salah/ (semua prediksi salah). `yolo/training/` berisi kurva training model final.
Waktu YOLO di CPU: `uv run scripts/evaluate.py --task rps --method yolo --device cpu`.
