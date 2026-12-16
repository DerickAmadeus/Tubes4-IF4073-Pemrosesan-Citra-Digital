# Eksperimen tuning metode klasik Cards (valid set, 1040 citra)

Semua model dilatih hanya dari train set (3640 citra). Valid set hanya dipakai untuk membandingkan varian.
Test set (520 citra) dievaluasi satu kali di akhir, setelah konfigurasi final dipilih.

Pipeline: deteksi kontur kartu → warp perspektif 200x300 → potong pojok kiri-atas dan pojok kanan-bawah
(kartu diputar 180°) → HOG + piksel biner (+ warna untuk suit) → SVM RBF terpisah untuk Rank (13) dan Suit (4).

## Analisis kesalahan model awal

Model awal: valid 0.822, dengan 114 citra tidak terdeteksi dan 71 salah label.
Dari 71 salah label: 56 salah rank, 10 salah suit, 5 salah keduanya. Jika kartu terdeteksi, label benar 92.3%.

Penyebab 114 citra tidak terdeteksi:

| Penyebab | Jumlah | Keterangan |
|---|---|---|
| Rasio sisi 1.70-1.86 ditolak (`aspect_max` 1.68) | 48 | kartu sintetis direntangkan; segmentasi bersih (rectangularity 0.87-0.95) |
| Rectangularity < 0.80 | 35 | kontur kartu sedikit tertutup atau sudut membulat |
| Rectangularity < 0.68 (fallback) | 5 | |
| Mask menyatu dengan latar / terpecah | 18 | latar terang atau kartu bertumpuk |
| Menyentuh tepi citra | 4 | |
| Citra gelap | 3 | |
| Luas di luar batas | 1 | |

Penyebab salah label: warp yang longgar atau miring membuat salah satu pojok berisi latar.
Rata-rata probabilitas kedua pojok lalu tertarik oleh pojok yang rusak.

## Tahap 1: fusi dua pojok (model awal, tanpa training ulang)

Kualitas pojok = fraksi piksel "kertas" (HSV S < 70 dan V > 140) di area pojok; median 0.84.

| Fusi | Akurasi | Akurasi jika terdeteksi |
|---|---|---|
| rata-rata (awal) | 0.822 | 0.923 |
| perkalian | 0.812 | 0.911 |
| pojok paling yakin | 0.826 | 0.928 |
| **berbobot kualitas (w = q² + 0.001)** | **0.834** | **0.936** |

## Tahap 2: grid search SVM Rank (detektor awal, 27 kombinasi x 4 fusi)

`scripts/tune_classic_cards_clf.py --stage grid`, hasil lengkap di `tuning_clf.csv`.
Grid: C {3, 10, 30} x gamma {0.5, 1, 2} x `gamma="scale"` x q_min {0, 0.3, 0.5}.
q_min membuang pojok train yang kualitasnya di bawah ambang.

| C | gamma | q_min | Akurasi (fusi kualitas) |
|---|---|---|---|
| 30 | 1x | 0 | **0.836** |
| 30 | 1x | 0.3 | 0.836 |
| 10 | 1x | 0 | 0.834 |
| 3 | 1x | 0 | 0.834 |
| 3 | 0.5x | 0.5 | 0.820 |

Dengan fusi kualitas, semua konfigurasi berada di 0.820-0.836, jadi hyperparameter SVM bukan sumber kesalahan utama.
Fusi kualitas selalu terbaik di setiap kombinasi. q_min > 0 tidak membantu, sehingga dipakai q_min = 0.

## Tahap 3: parameter deteksi kartu (SVM C 30, fusi kualitas)

Hasil lengkap di `tuning_clf_det.csv`.
`refine` = warp dua tahap: warp longgar (margin 12%), segmentasi ulang kertas, lalu `minAreaRect`
pada komponen di tengah. Hasilnya dipakai hanya jika luas (0.75-1.12x) dan rasio sisi (1.25-1.65) wajar.

| aspect_max | min_rect | fb_rect | refine | Terdeteksi | Akurasi |
|---|---|---|---|---|---|
| 1.68 (awal) | 0.80 | 0.68 | tidak | 0.890 | 0.836 |
| 1.80 | 0.80 | 0.68 | tidak | 0.931 | 0.875 |
| 1.90 | 0.80 | 0.68 | tidak | 0.942 | 0.886 |
| 2.00 | 0.80 | 0.68 | tidak | 0.943 | 0.886 |
| 1.90 | 0.72 | 0.68 | tidak | 0.953 | 0.864 |
| 1.90 | 0.80 | 0.60 | tidak | 0.944 | 0.885 |
| **1.90** | **0.80** | **0.68** | **ya** | **0.942** | **0.888** |

- Melonggarkan `aspect_max` ke 1.9 memulihkan hampir semua kartu sintetis yang direntangkan; 2.0 tidak menambah.
- Menurunkan `min_rect` ke 0.72 menambah deteksi, tetapi warp yang didapat buruk sehingga akurasi turun ~0.02.
- Dengan `min_rect` 0.80, `refine` menambah 1-2 citra benar di setiap konfigurasi
  (dengan 0.72 hasilnya sama atau turun 1 citra).

## Tahap 4: augmentasi pojok saat training (detektor awal, C 30, fusi kualitas)

Setiap pojok train ditambah salinan dengan geseran acak dx, dy ∈ [-2, 4] piksel dan skala 0.9-1.15,
meniru warp yang sedikit meleset.

| Salinan aug/pojok | Sampel train | Akurasi | Akurasi jika terdeteksi | Waktu fit |
|---|---|---|---|---|
| 0 | 6484 | 0.836 | 0.938 | 312 s |
| 1 | 12968 | 0.848 | 0.953 | 971 s |
| 2 | 19452 | 0.850 | 0.955 | 2053 s |

## Kandidat final (detektor refine + aspect_max 1.9, dilatih ulang dengan `train_classic_cards.py`)

Train: 3400 dari 3640 kartu terdeteksi.

| Model | Akurasi valid | Rank | Suit | Waktu/citra | Support vector Rank |
|---|---|---|---|---|---|
| awal | 0.822 | - | - | 57 ms | 4612 |
| A (aug 0) | 0.887 | 0.894 | 0.934 | 57 ms | 4822 |
| **C (aug 1)** | **0.903** | **0.907** | **0.938** | **69 ms** | **9116** |
| B (aug 2) | 0.896 | 0.901 | 0.937 | 79 ms | 12871 |

Rank dan suit dihitung terhadap seluruh 1040 citra; citra yang tidak terdeteksi dihitung salah.
Kandidat C dipilih: valid tertinggi, dengan tambahan waktu +12 ms/citra.

Konfigurasi final:
- Deteksi: `refine=True`, `aspect_max=1.9`, `min_rect=0.80`, `fb_rect=0.68`.
- Rank: SVM RBF C 30, gamma `scale`. Suit: SVM RBF C 5.
- 1 salinan augmentasi per pojok, q_min 0.
- Fusi pojok berbobot kualitas.

## Hasil test set (dievaluasi satu kali)

| Model | Accuracy | Macro F1 | Tidak terdeteksi | Salah label (rank / suit / keduanya) | Akurasi jika terdeteksi | Waktu/citra |
|---|---|---|---|---|---|---|
| awal | 0.802 | 0.849 | 65 | 38 (31 / 4 / 3) | 0.917 | ~41 ms* |
| **final** | **0.883** | **0.910** | **37** | **24 (18 / 3 / 3)** | **0.950** | **~70 ms** |

\* diukur pada sesi sebelumnya. Pada pengukuran berdampingan di mesin yang sama, model awal 57 ms dan model final 69 ms.

Dibandingkan model awal: 46 citra test menjadi benar dan 4 menjadi salah.
Kesalahan rank yang tersisa menyebar antar angka yang bentuknya mirip (7↔2, 8↔9, 3↔5/8).

## Reproduksi

```bash
uv run scripts/tune_classic_cards_clf.py --stage fusion   # tahap 1 (pakai model yang ada)
uv run scripts/tune_classic_cards_clf.py --stage grid     # tahap 2
uv run scripts/tune_classic_cards_clf.py --stage det      # tahap 3
uv run scripts/tune_classic_cards_clf.py --stage aug      # tahap 4
uv run scripts/train_classic_cards.py                     # model final (~18 menit, default = konfigurasi final)
```
