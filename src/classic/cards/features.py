import cv2
import numpy as np
from skimage.feature import hog

RANK_SIZE = (32, 48)  # (width, height)
SUIT_SIZE = (32, 32)  # (width, height)
PAPER_S_MAX, PAPER_V_MIN = 70, 140  # piksel "kertas kartu": saturasi rendah & terang (HSV OpenCV)


def paper_mask(img_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 0, PAPER_V_MIN), (180, PAPER_S_MAX, 255))


def corner_quality(corner_bgr: np.ndarray) -> float:
    """Fraksi piksel kertas pada crop pojok. Pojok yang benar ~0.6-0.9; pojok yang meleset ke latar
    (bata, karpet, kayu) jauh lebih rendah sehingga bisa diberi bobot kecil saat menggabungkan dua pojok."""
    return float(np.count_nonzero(paper_mask(corner_bgr))) / max(corner_bgr.shape[0] * corner_bgr.shape[1], 1)


def _binarize_ink(patch_bgr: np.ndarray) -> np.ndarray:
    """Segmentasi warna (hitam/merah) menjadi putih (255) di atas latar hitam (0)."""
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def _tight_crop_zone(zone_bgr: np.ndarray, zone_bin: np.ndarray, out_size: tuple[int, int]):
    """Ambil bounding box rapat dari komponen warna valid (menggabungkan digit '1' dan '0')."""
    h, w = zone_bin.shape[:2]
    contours, _ = cv2.findContours(zone_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 12:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        # Abaikan garis bingkai tipis di pinggir kanan kartu wajah (J, Q, K)
        if x > int(0.80 * w) and bw <= 4:
            continue
        boxes.append((x, y, x + bw, y + bh))

    if boxes:
        x1 = max(0, min(b[0] for b in boxes) - 1)
        y1 = max(0, min(b[1] for b in boxes) - 1)
        x2 = min(w, max(b[2] for b in boxes) + 1)
        y2 = min(h, max(b[3] for b in boxes) + 1)
        crop_bgr = zone_bgr[y1:y2, x1:x2]
        crop_bin = zone_bin[y1:y2, x1:x2]
    else:
        crop_bgr = zone_bgr
        crop_bin = zone_bin

    res_bgr = cv2.resize(crop_bgr, out_size, interpolation=cv2.INTER_AREA)
    res_bin = cv2.resize(crop_bin, out_size, interpolation=cv2.INTER_AREA)
    _, res_bin = cv2.threshold(res_bin, 127, 255, cv2.THRESH_BINARY)
    return res_bgr, res_bin


def split_rank_suit(corner_bgr: np.ndarray):
    """Pisahkan potongan pojok (36x94) menjadi patch Rank (atas) dan Suit (bawah)."""
    h, _ = corner_bgr.shape[:2]
    y_split = int(0.52 * h)

    # Zona Rank (bagian atas) dan Zona Suit (bagian bawah)
    rank_zone = corner_bgr[:y_split, :]
    suit_zone = corner_bgr[int(0.46 * h) :, :]

    rank_bin_raw = _binarize_ink(rank_zone)
    suit_bin_raw = _binarize_ink(suit_zone)

    rank_bgr, rank_bin = _tight_crop_zone(rank_zone, rank_bin_raw, RANK_SIZE)
    suit_bgr, suit_bin = _tight_crop_zone(suit_zone, suit_bin_raw, SUIT_SIZE)
    return rank_bgr, rank_bin, suit_bgr, suit_bin


def extract_rank_features(rank_bin: np.ndarray) -> np.ndarray:
    """Gabungan HOG + piksel biner ter-normalisasi untuk klasifikasi 13 Rank."""
    feat_hog = hog(
        rank_bin,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    small = cv2.resize(rank_bin, (16, 24), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return np.concatenate([feat_hog.astype(np.float32), small.ravel()])


def extract_suit_features(suit_bgr: np.ndarray, suit_bin: np.ndarray) -> np.ndarray:
    """Gabungan HOG + piksel biner + fitur warna merah/hitam untuk klasifikasi 4 Suit."""
    feat_hog = hog(
        suit_bin,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    small = cv2.resize(suit_bin, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    # Fitur warna pada piksel untuk memisahkan Merah (H, D) vs Hitam (C, S)
    ink_mask = suit_bin > 127
    if np.any(ink_mask):
        ink_bgr = suit_bgr[ink_mask].astype(np.float32) / 255.0
        b_mean, g_mean, r_mean = ink_bgr.mean(axis=0)
        redness = r_mean - 0.5 * (g_mean + b_mean)
        red_ratio = float(np.mean((ink_bgr[:, 2] - ink_bgr[:, 0]) > 0.15))
    else:
        b_mean = g_mean = r_mean = redness = red_ratio = 0.0

    color_feat = np.array([b_mean, g_mean, r_mean, redness, red_ratio], dtype=np.float32)
    return np.concatenate([feat_hog.astype(np.float32), small.ravel(), color_feat])


def extract_corner_features(corner_bgr: np.ndarray):
    """Ekstrak vektor fitur Rank dan Suit sekaligus dari satu potongan pojok."""
    _, rank_bin, suit_bgr, suit_bin = split_rank_suit(corner_bgr)
    f_rank = extract_rank_features(rank_bin)
    f_suit = extract_suit_features(suit_bgr, suit_bin)
    return f_rank, f_suit, rank_bin, suit_bin