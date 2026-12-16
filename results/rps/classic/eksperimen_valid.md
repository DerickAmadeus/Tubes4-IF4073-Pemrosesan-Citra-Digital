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

Konfigurasi v1: HOG + skin + konteks 2x + posisi/ukuran, 25 sampel latar/citra, 4 putaran mining,
re-ranker StandardScaler -> PCA 256 -> SVC RBF (C = 3, probability=True), top-30 kandidat.
Valid 0.775, test 0.797.

## Tuning hyperparameter (v2)

### Grid search re-ranker (detektor tetap, 36 kombinasi)
`scripts/tune_classic_rps.py`, hasil lengkap di `tuning_reranker.csv`.
Grid: top-k {20, 30, 50} x C {1, 3, 10} x PCA {128, 256} x sampel latar/citra {25, 40}.

| top-k | C | PCA | latar | Akurasi | Lokalisasi |
|---|---|---|---|---|---|
| 50 | 3 | 128 | 25 | 0.826 | 0.638 |
| 50 | 10 | 128 | 25 | 0.812 | 0.630 |
| 50 | 3 | 128 | 40 | 0.797 | 0.681 |
| 30 | 3 | 256 | 25 (v1) | 0.775 | 0.652 |
| 20 | 1 | 256 | 40 | 0.732 | 0.609 |

Rata-rata per top-k: 50 > 30 > 20 (kandidat lebih banyak = tangan lebih sering ikut terambil).

### Varian detektor (re-ranker top-50, C 3, PCA 128, latar 25)
Log di `tuning_detector/`.

| Detektor | recall@50 akhir | Akurasi |
|---|---|---|
| v1 (C 0.01, mining 4, 8 hard/citra) | 0.92 | 0.790 |
| mining 6 putaran | 0.899 | 0.790 |
| C detektor 0.1 | 0.891 | 0.768 |

Mining lebih dari 4 putaran tidak menaikkan recall; detektor v1 dipertahankan.

### Stabilitas terhadap seed sampling (3 seed) dan ensemble
`tuning_reranker_seeds.csv`. Satu run tunggal bisa bergeser ~0.03 hanya karena sampel acak berbeda,
sehingga konfigurasi dipilih dari rata-rata 3 seed.

| top-k | C | PCA | latar | Akurasi per seed | Rata-rata | Ensemble 3 seed |
|---|---|---|---|---|---|---|
| 50 | 3 | 128 | 25 | 0.826 / 0.797 / 0.804 | 0.809 | 0.812 |
| 50 | 3 | 128 | 40 | 0.797 / 0.812 / 0.826 | 0.812 | 0.790 |
| 50 | 10 | 128 | 25 | 0.812 / 0.804 / 0.826 | 0.814 | 0.812 |
| 50 | 3 | 256 | 40 | 0.797 / 0.775 / 0.790 | 0.788 | 0.797 |
| 30 | 3 | 256 | 25 (v1) | 0.775 / 0.797 / 0.754 | 0.775 | 0.768 |

Ensemble tidak lebih baik dari rata-rata model tunggal, sehingga tidak dipakai.

### Flip test-time augmentation dan skor detektor sebagai fitur (3 seed)

| Varian | Akurasi per seed | Rata-rata |
|---|---|---|
| dasar | 0.826 / 0.797 / 0.804 | 0.809 |
| + flip TTA | 0.826 / 0.841 / 0.819 | 0.829 |
| + skor & peringkat detektor | 0.812 / 0.812 / 0.833 | 0.819 |
| + skor + TTA | 0.833 / 0.812 / 0.819 | 0.821 |

Flip TTA (rata-rata probabilitas kandidat asli dan cerminannya; gestur tidak berubah saat dicerminkan)
naik konsisten di semua seed. Skor detektor tidak menambah di atas TTA.

Konfigurasi v2 (final): detektor v1 + re-ranker top-50, PCA 128, C 3, latar 25 + flip TTA.
Valid lewat pipeline lengkap: 0.790 tanpa TTA, 0.812 dengan TTA.

### Gamma RBF re-ranker (3 seed, tanpa TTA)
`uv run scripts/tune_classic_rps.py --gamma-study`, hasil di `tuning_reranker_gamma.csv`.
Konfigurasi v2 (top-50, C 3, PCA 128, latar 25). Gamma dinyatakan sebagai kelipatan `gamma="scale"`
(1 / (n_fitur x varians keluaran PCA)).

| gamma | Akurasi per seed | Rata-rata | Waktu fit |
|---|---|---|---|
| 0.5x | 0.754 / 0.732 / 0.754 | 0.746 | ~255 s |
| **1x (`scale`, v2)** | **0.826 / 0.797 / 0.804** | **0.809** | ~310 s |
| 2x | 0.819 / 0.804 / 0.804 | 0.809 | ~560 s |
| 4x | 0.775 / 0.775 / 0.775 | 0.775 | ~1900 s |

Gamma default sudah optimal (2x sama akurasinya tetapi fit ~2x lebih lama), sehingga model v2 tidak diubah.

## Analisis contoh salah di valid set (model v2)

Model v2 salah pada 26 dari 138 citra valid. Jika kotak tangan diambil dari GT, gestur benar 92%,
jadi sebagian besar kesalahan berasal dari pemilihan jendela, bukan klasifikasi gestur.
Pada 17 dari 26 kesalahan, detektor sudah mengusulkan jendela yang tepat (IoU >= 0.5 terhadap GT persegi)
dan re-ranker mengenali gesturnya dengan benar, tetapi jendela lain mendapat skor tangan lebih tinggi.

| Pola | Contoh | Keterangan |
|---|---|---|
| Wajah terpilih | 00030, 00040, 00126, 00123 | wajah juga berwarna kulit dan HOG-nya mirip tangan |
| Jendela mencakup wajah + tangan / badan | 00011, 00055, 00110, 00015 | jendela besar mendapat skor tangan tinggi |
| Jendela hanya sebagian tangan / lengan | 00012, 00024, 00027, 00107, 00137 | bagian jari paper terbaca scissors, lengan terbaca scissors |
| Gestur salah walau lokalisasi kena | 00075, 00128, 00135, 00138 | scissors dengan jari rapat terbaca rock |

`valid_00050.jpg` tampaknya salah anotasi (tangan datar, label rock); klasik dan YOLO memprediksi paper.

Perbaikan yang dicoba (parameter v2 tetap, tanpa tuning):

| Perbaikan | Hasil valid | Keputusan |
|---|---|---|
| Skor tangan x (1 - fraksi kandidat yang tertutup wajah), wajah dari cascade LBP Viola-Jones (scikit-image) | 0.812 -> 0.819 (5 diperbaiki, 4 rusak), +137 ms | tidak dipakai: detektor wajah salah mendeteksi kepalan sebagai wajah dan kotaknya sering meleset |
| Buang kandidat dengan IoU >= 0.5 terhadap wajah | 0.812 -> 0.812 | tidak dipakai: jendela wajah lebih besar dari kotak wajah (IoU 0.42-0.45) |
| Voting gestur dari jendela yang bertumpuk dengan jendela terbaik | 0.790 (pusat saling masuk), 0.804 (IoU >= 0.3) | tidak dipakai |
| Hard negative mining re-ranker di train (jendela latar yang diklasifikasikan tangan), 3 seed | rata-rata 0.829 -> 0.826 | tidak dipakai: hanya ~150 hard negative karena re-ranker sudah hampir hafal train |
| Augmentasi rotasi untuk tangan horizontal | tidak dicoba | proporsi kotak lebar di train (46%) dan valid (48%) sama, akurasi kotak lebar 0.818 vs 0.806 |

Kesimpulan: kesalahan tersisa adalah masalah generalisasi re-ranker ke latar yang belum pernah dilihat
(483 citra train). Model v2 dipertahankan.

## Reproduksi model final

`uv run scripts/train_classic_rps.py` dari nol (detektor + re-ranker, seed 0) menghasilkan model yang identik dengan
`models/classic/rps_classic.joblib`: bobot detektor dan probabilitas re-ranker sama persis, valid 0.812. Log: `train_log.txt`.
