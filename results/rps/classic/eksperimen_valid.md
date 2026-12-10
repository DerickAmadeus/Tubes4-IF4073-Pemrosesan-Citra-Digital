# Eksperimen pemilihan metode klasik RPS (valid set, 138 citra)

Semua model dilatih hanya dari train set. Valid set hanya dipakai untuk membandingkan varian.

## Data
- Ukuran citra bervariasi (416x416 s.d. 3840x2160), diperkecil ke sisi terpanjang 640.
- Tangan kecil: median luas bbox ~10% citra, sisi persegi bbox ~0.45 x sisi terpendek citra.
- Rasio w/h bbox: paper ~1.9 (tangan datar), rock ~1.1, scissors ~1.3.
- Latar: wajah, lengan, pakaian, dan dinding kayu sering berwarna mirip kulit.

## Tahap 1: detektor tangan HOG + skin + SVM linear (sliding window)
Recall = proporsi citra dengan jendela IoU >= 0.5 terhadap bbox persegi GT.

| Putaran hard negative mining | recall@1 | recall@3 |
|---|---|---|
| 0 | 0.116 | 0.254 |
| 1 | 0.203 | 0.377 |
| 2 | 0.275 | 0.435 |
| 3 | 0.333 | 0.486 |

Setelah 3 putaran: recall@10 = 0.674, recall@20 = 0.783, recall@50 = 0.906.
Kesalahan top-1 terbanyak: wajah, dan jendela yang hanya mencakup sebagian tangan.
Karena itu detektor linear dipakai sebagai pengusul kandidat (top-30), bukan keputusan akhir.

## Tahap 2: re-ranker SVM RBF 4 kelas (paper, rock, scissors, latar) pada top-30 kandidat

| Fitur re-ranker | Sampel latar/citra | Lokalisasi @0.5 | Akurasi | Akurasi jika lokalisasi benar |
|---|---|---|---|---|
| HOG 64 + skin (tanpa konteks) | 12 | 0.587 | 0.761 | - |
| + HOG konteks 2x + skin konteks + posisi/ukuran | 12 | 0.616 | 0.754 | 0.953 |
| + histogram Cr/Cb | 12 | 0.630 | 0.775 | 0.954 |
| + sampel latar 2x | 25 | 0.652 | 0.804 | 0.944 |

- C = 3 dan C = 10 memberikan hasil sama, dipilih C = 3.
- Pemilihan kandidat: argmax P(tangan) setara dengan voting berbobot, dipakai argmax (lebih sederhana).
- Kesimpulan: jika tangan berhasil dilokalisasi, klasifikasi gestur ~95% benar; kesalahan utama berasal dari lokalisasi.

## Probabilitas re-ranker (detektor final 4 putaran mining, kandidat sama)

| Re-ranker | Histogram Cr/Cb | Lokalisasi @0.5 | Akurasi |
|---|---|---|---|
| SVC(probability=True) (Platt + pairwise coupling) | ya | 0.688 | 0.775 |
| SVC(probability=True) | tidak | 0.688 | 0.775 |
| CalibratedClassifierCV(SVC, sigmoid, one-vs-rest) | ya | 0.572 | 0.754 |
| CalibratedClassifierCV(SVC, sigmoid, one-vs-rest) | tidak | 0.594 | 0.739 |

- Kandidat dipilih dengan P(tangan) = 1 - P(latar), sehingga kualitas probabilitas multikelas menentukan lokalisasi.
  Kalibrasi one-vs-rest menurunkan lokalisasi ~0.1.
- Histogram Cr/Cb tidak menambah akurasi, sehingga dibuang.
- Variasi acak sampel train (jitter, negatif acak) menggeser akurasi valid sekitar +-0.04 (1 citra = 0.7%).

Konfigurasi akhir: HOG + skin + konteks 2x + posisi/ukuran, 25 sampel latar/citra, 4 putaran mining,
re-ranker StandardScaler -> PCA 256 -> SVC RBF (C = 3, probability=True).
