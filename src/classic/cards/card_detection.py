from dataclasses import dataclass

import cv2
import numpy as np

from src import config

CARD_W, CARD_H = 200, 300
CORNER_X1, CORNER_X2 = 2, 38   # ~18% lebar kartu
CORNER_Y1, CORNER_Y2 = 2, 96   # ~32% tinggi kartu


@dataclass
class CardDetection:
    box: tuple[float, float, float, float]  # (x1, y1, x2, y2) koordinat citra asli
    quad: np.ndarray                        # 4 titik sudut (4, 2) koordinat citra asli
    warped: np.ndarray                      # citra kartu tegak 200x300 (BGR)
    corner: np.ndarray                      # crop pojok kiri-atas (BGR)
    corner_alt: np.ndarray                  # crop pojok kanan-bawah diputar 180° (BGR)
    mask: np.ndarray                        # mask biner terbaik (untuk visualisasi GUI)
    vis_contour: np.ndarray                 # visualisasi kontur pada citra


def _resize_for_work(img: np.ndarray, max_side: int = config.CLASSIC_MAX_SIDE):
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = img.copy()
    return small, scale


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Isi lubang internal (simbol merah/hitam di dalam kartu) agar kontur solid."""
    h, w = mask.shape
    ff = mask.copy()
    ff[0, :] = 0
    ff[-1, :] = 0
    ff[:, 0] = 0
    ff[:, -1] = 0
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, flood_mask, (0, 0), 255)
    return mask | cv2.bitwise_not(ff)


def _primary_masks(img: np.ndarray) -> list[np.ndarray]:
    """Tahap 1: Mask presisi tinggi (Otsu + HSV putih dengan pengisian lubang simbol)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))

    masks = []
    _, m_otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(_fill_holes(cv2.morphologyEx(m_otsu, cv2.MORPH_CLOSE, k9)))

    for v_min, s_max in [(160, 75), (185, 65), (140, 85), (200, 55)]:
        m_white = cv2.inRange(hsv, (0, 0, v_min), (180, s_max, 255))
        m_white = cv2.morphologyEx(m_white, cv2.MORPH_CLOSE, k9)
        m_white = cv2.morphologyEx(m_white, cv2.MORPH_OPEN, k5)
        masks.append(_fill_holes(m_white))

    return masks


def _fallback_masks(img: np.ndarray) -> list[np.ndarray]:
    """Tahap 2 (Fallback, mode std_plus_adaptive): tekstur halus + adaptive threshold + CLAHE-Otsu."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))

    f_gray = blur.astype(np.float32)
    local_mean = cv2.blur(f_gray, (11, 11))
    local_sq = cv2.blur(f_gray * f_gray, (11, 11))
    local_std = np.sqrt(np.maximum(0.0, local_sq - local_mean * local_mean))

    masks = []
    for std_max, v_min in [(8.0, 150.0), (11.0, 135.0), (6.0, 170.0)]:
        m = ((local_std < std_max) & (local_mean > v_min) & (hsv[:, :, 1] < 80)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k9)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k5)
        masks.append(_fill_holes(m))

    m_adap = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -5
    )
    m_adap = cv2.morphologyEx(m_adap, cv2.MORPH_CLOSE, k9)
    m_adap = cv2.morphologyEx(m_adap, cv2.MORPH_OPEN, k5)
    masks.append(_fill_holes(m_adap))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(blur)
    _, m_clahe = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m_clahe = cv2.morphologyEx(m_clahe, cv2.MORPH_CLOSE, k9)
    masks.append(_fill_holes(m_clahe))

    return masks


def _find_best_card_in_masks(
    masks: list[np.ndarray],
    gray: np.ndarray,
    sat: np.ndarray,
    min_rect: float = 0.80,
    max_area: float = 0.60,
    aspect_min: float = 1.18,
    aspect_max: float = 1.68,
):
    h, w = gray.shape[:2]
    img_area = float(h * w)

    best_score = -1.0
    best_rect = None
    best_mask = None

    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            area_ratio = area / img_area
            if area_ratio < 0.03 or area_ratio > max_area:
                continue

            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            if rw < 25 or rh < 25:
                continue

            rect_area = rw * rh
            rectangularity = area / rect_area
            if rectangularity < min_rect:
                continue

            aspect = max(rw, rh) / min(rw, rh)
            if not (aspect_min <= aspect <= aspect_max):
                continue

            cnt_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
            mean_val = cv2.mean(gray, mask=cnt_mask)[0] / 255.0
            mean_sat = cv2.mean(sat, mask=cnt_mask)[0] / 255.0
            if mean_val < 0.45 or mean_sat > 0.38:
                continue

            aspect_score = max(0.0, 1.0 - abs(aspect - 1.40) / 0.30)
            score = 0.45 * rectangularity + 0.35 * aspect_score + 0.20 * mean_val
            if score > best_score:
                best_score = score
                best_rect = rect
                best_mask = mask

    return best_rect, best_mask


def _order_quad_portrait(pts: np.ndarray) -> np.ndarray:
    """Urutkan 4 titik sudut menjadi [TL, TR, BR, BL] dengan orientasi portrait (tinggi > lebar)."""
    pts = pts.astype(np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]

    w_edge = np.linalg.norm(pts[1] - pts[0])
    h_edge = np.linalg.norm(pts[2] - pts[1])
    if w_edge > h_edge:
        pts = np.roll(pts, -1, axis=0)
    return pts


def _refine_quad(small: np.ndarray, quad: np.ndarray, margin: float = 0.12) -> np.ndarray:
    """Tahap warp kedua: warp longgar (dengan margin) dari quad awal, cari ulang tepi kertas kartu di sana,
    lalu kembalikan quad yang lebih pas. Jika hasilnya tidak masuk akal, quad awal dipakai."""
    from .features import paper_mask

    mx, my = round(CARD_W * margin), round(CARD_H * margin)
    W, H = CARD_W + 2 * mx, CARD_H + 2 * my
    dst = np.array([[mx, my], [mx + CARD_W - 1, my], [mx + CARD_W - 1, my + CARD_H - 1], [mx, my + CARD_H - 1]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    loose = cv2.warpPerspective(small, M, (W, H), borderMode=cv2.BORDER_REPLICATE)

    paper = cv2.morphologyEx(paper_mask(loose), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    paper = _fill_holes(cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)))
    _, labels = cv2.connectedComponents(paper)
    c = labels[H // 2, W // 2]  # komponen kertas yang memuat pusat kartu
    if c == 0:
        return quad
    contours, _ = cv2.findContours((labels == c).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    rw, rh = rect[1]
    if min(rw, rh) < 1:
        return quad
    area_ratio = rw * rh / (CARD_W * CARD_H)
    aspect = max(rw, rh) / min(rw, rh)
    if not (0.75 <= area_ratio <= 1.12 and 1.25 <= aspect <= 1.65):
        return quad  # kertas menyatu dengan latar terang / kartu terpotong
    q = _order_quad_portrait(cv2.boxPoints(rect))
    return cv2.perspectiveTransform(q[None], np.linalg.inv(M))[0].astype(np.float32)


def _extract_corners(warped: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Potong pojok kiri-atas dan pojok kanan-bawah (diputar 180°) dari kartu 200x300."""
    tl = warped[CORNER_Y1:CORNER_Y2, CORNER_X1:CORNER_X2].copy()
    rot180 = cv2.rotate(warped, cv2.ROTATE_180)
    br = rot180[CORNER_Y1:CORNER_Y2, CORNER_X1:CORNER_X2].copy()
    return tl, br


def detect_card(img: np.ndarray, refine: bool = False, min_rect: float = 0.80, fb_rect: float = 0.68,
                aspect_max: float = 1.68) -> CardDetection | None:
    """Deteksi satu kartu utuh pada citra BGR dan lakukan perspective warp.
    refine=True menambahkan warp tahap kedua yang menyelaraskan ulang tepi kartu (_refine_quad).
    min_rect / fb_rect: rektangularitas minimum mask utama / fallback; aspect_max: rasio sisi kartu maksimum
    (kartu pada dataset sintetis bisa teregang hingga ~1.9)."""
    small, scale = _resize_for_work(img)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]

    # Tahap 1: Deteksi kartu dengan mask presisi tinggi (Otsu + HSV putih + pengisian lubang simbol)
    best_rect, best_mask = _find_best_card_in_masks(
        _primary_masks(small),
        gray,
        sat,
        min_rect=min_rect,
        max_area=0.60,
        aspect_min=1.18,
        aspect_max=aspect_max,
    )

    # Tahap 2: Fallback (std_plus_adaptive untuk latar kerikil / gradasi)
    if best_rect is None:
        best_rect, best_mask = _find_best_card_in_masks(
            _fallback_masks(small),
            gray,
            sat,
            min_rect=fb_rect,
            max_area=0.60,
            aspect_min=1.18,
            aspect_max=aspect_max,
        )

    if best_rect is None:
        return None

    quad_small = _order_quad_portrait(cv2.boxPoints(best_rect))
    if refine:
        quad_small = _refine_quad(small, quad_small)
    dst = np.array(
        [[0, 0], [CARD_W - 1, 0], [CARD_W - 1, CARD_H - 1], [0, CARD_H - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(quad_small, dst)
    warped = cv2.warpPerspective(small, M, (CARD_W, CARD_H))
    corner, corner_alt = _extract_corners(warped)

    vis = small.copy()
    cv2.polylines(vis, [np.int32(quad_small)], True, (0, 220, 0), 2)

    quad_orig = quad_small / scale
    x1, y1 = quad_orig.min(axis=0)
    x2, y2 = quad_orig.max(axis=0)
    box = (float(x1), float(y1), float(x2), float(y2))

    return CardDetection(
        box=box,
        quad=quad_orig,
        warped=warped,
        corner=corner,
        corner_alt=corner_alt,
        mask=best_mask,
        vis_contour=vis,
    )


if __name__ == "__main__":
    test_dir = config.ROOT / "test_images" / "cards"
    out_dir = config.RESULTS_DIR / "cards" / "debug_detection"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(p for p in test_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"Menguji deteksi kartu pada {len(paths)} citra di {test_dir}...")

    for p in paths:
        img = cv2.imread(str(p))
        det = detect_card(img)
        if det is None:
            print(f"  [GAGAL] {p.name}")
            continue

        print(f"  [OK]    {p.name} -> box={tuple(round(v) for v in det.box)}")
        cv2.imwrite(str(out_dir / f"{p.stem}_1_contour.png"), det.vis_contour)
        cv2.imwrite(str(out_dir / f"{p.stem}_2_warped.png"), det.warped)
        cv2.imwrite(str(out_dir / f"{p.stem}_3_corner.png"), det.corner)
        cv2.imwrite(str(out_dir / f"{p.stem}_4_corner_alt.png"), det.corner_alt)

    print(f"Hasil visualisasi disimpan ke: {out_dir}")