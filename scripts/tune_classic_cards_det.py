"""Grid search parameter deteksi kartu klasik pada valid set.

Hasil: results/cards/classic/tuning_det.csv
Contoh: uv run scripts/tune_classic_cards_det.py --jobs 4
"""

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.classic.cards.card_detection import (  # noqa: E402
    CARD_H,
    CARD_W,
    _extract_corners,
    _fill_holes,
    _order_quad_portrait,
    _primary_masks,
    _resize_for_work,
)
from src.classic.cards.features import extract_corner_features  # noqa: E402
from src.classic.cards.recognizer import CardsClassicRecognizer  # noqa: E402
from src.common.dataset import load_split, read_image, yolo_to_xyxy  # noqa: E402


def box_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def get_gt_box(sample, img_w: int, img_h: int):
    """Konversi GT bbox YOLO (xc, yc, w, h) ter-normalisasi ke (x1, y1, x2, y2) piksel."""
    b = getattr(sample, "bbox", None)
    if b is None or len(b) != 4:
        return None
    return yolo_to_xyxy(b, img_w, img_h)


def _fallback_masks_tuned(img: np.ndarray, mode: str) -> list[np.ndarray]:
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

    if mode == "std_plus_adaptive":
        # Adaptive threshold untuk kartu bergradasi / bayangan lembut
        m_adap = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -5
        )
        m_adap = cv2.morphologyEx(m_adap, cv2.MORPH_CLOSE, k9)
        m_adap = cv2.morphologyEx(m_adap, cv2.MORPH_OPEN, k5)
        masks.append(_fill_holes(m_adap))

        # CLAHE + Otsu untuk kontras rendah
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(blur)
        _, m_clahe = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m_clahe = cv2.morphologyEx(m_clahe, cv2.MORPH_CLOSE, k9)
        masks.append(_fill_holes(m_clahe))

    return masks


def _find_best_rect(masks, gray, sat, min_rect: float, max_area: float, aspect_min: float, aspect_max: float):
    h, w = gray.shape[:2]
    img_area = float(h * w)
    best_score = -1.0
    best_rect = None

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

            rectangularity = area / (rw * rh)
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

    return best_rect


def detect_and_predict(small, scale, rec: CardsClassicRecognizer, cfg: dict):
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]

    best_rect = _find_best_rect(
        _primary_masks(small),
        gray,
        sat,
        min_rect=cfg["p_rect"],
        max_area=cfg["max_area"],
        aspect_min=cfg["asp_min"],
        aspect_max=cfg["asp_max"],
    )
    if best_rect is None:
        best_rect = _find_best_rect(
            _fallback_masks_tuned(small, cfg["fb_mode"]),
            gray,
            sat,
            min_rect=cfg["fb_rect"],
            max_area=cfg["max_area"],
            aspect_min=cfg["asp_min"],
            aspect_max=cfg["asp_max"],
        )

    if best_rect is None:
        return None, -1

    quad_small = _order_quad_portrait(cv2.boxPoints(best_rect))
    dst = np.array([[0, 0], [CARD_W - 1, 0], [CARD_W - 1, CARD_H - 1], [0, CARD_H - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad_small, dst)
    warped = cv2.warpPerspective(small, M, (CARD_W, CARD_H))
    corner, corner_alt = _extract_corners(warped)

    f_rank, f_suit, _, _ = extract_corner_features(corner)
    p_rank = rec.rank_clf.predict_proba(f_rank[None, :])[0]
    p_suit = rec.suit_clf.predict_proba(f_suit[None, :])[0]

    if rec.use_both_corners:
        f_rank2, f_suit2, _, _ = extract_corner_features(corner_alt)
        p_rank = 0.5 * (p_rank + rec.rank_clf.predict_proba(f_rank2[None, :])[0])
        p_suit = 0.5 * (p_suit + rec.suit_clf.predict_proba(f_suit2[None, :])[0])

    label = f"{rec.ranks[int(np.argmax(p_rank))]}{rec.suits[int(np.argmax(p_suit))]}"
    cls_id = rec._label_to_id.get(label, -1)

    quad_orig = quad_small / scale
    x1, y1 = quad_orig.min(axis=0)
    x2, y2 = quad_orig.max(axis=0)
    return (float(x1), float(y1), float(x2), float(y2)), cls_id


def eval_config(data, model_path: str, cfg: dict):
    rec = CardsClassicRecognizer.load(model_path)
    t0 = time.time()
    n = len(data)
    det_ok = acc_ok = iou50 = iou70 = wide_cnt = gt_cnt = 0

    for small, scale, class_id, gt_box in data:
        box, pred_id = detect_and_predict(small, scale, rec, cfg)
        if box is not None:
            det_ok += 1
            acc_ok += int(pred_id == class_id)
            if gt_box is not None:
                gt_cnt += 1
                v_iou = box_iou(box, gt_box)
                iou50 += int(v_iou >= 0.5)
                iou70 += int(v_iou >= 0.7)
                area_p = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
                area_g = max(1.0, (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1]))
                wide_cnt += int((area_p / area_g) > 1.35)

    return {
        **cfg,
        "det_rate": round(det_ok / n, 4),
        "valid_acc": round(acc_ok / n, 4),
        "cond_acc": round(acc_ok / max(1, det_ok), 4),
        "loc_iou50": round(iou50 / max(1, gt_cnt), 4) if gt_cnt else -1.0,
        "loc_iou70": round(iou70 / max(1, gt_cnt), 4) if gt_cnt else -1.0,
        "wide_rate": round(wide_cnt / max(1, gt_cnt), 4) if gt_cnt else -1.0,
        "eval_s": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.CARDS_CLASSIC_MODEL))
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "cards" / "classic" / "tuning_det.csv"))
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    valid = load_split(config.CARDS_DIR, "valid")
    print(f"Memuat {len(valid)} citra valid ke memori...", flush=True)
    data = []
    for s in valid:
        img = read_image(s.image_path)
        h, w = img.shape[:2]
        small, scale = _resize_for_work(img)
        data.append((small, scale, s.class_id, get_gt_box(s, w, h)))
    print(f"Selesai muat ({time.time() - t0:.1f} s)", flush=True)

    grid = [
        dict(p_rect=pr, fb_rect=fr, max_area=ma, asp_min=amin, asp_max=amax, fb_mode=fm)
        for pr, fr, ma, (amin, amax), fm in itertools.product(
            [0.76, 0.80],
            [0.68, 0.72, 0.75],
            [0.60, 0.70],
            [(1.18, 1.68), (1.20, 1.65)],
            ["std_only", "std_plus_adaptive"],
        )
    ]
    print(f"Menjalankan {len(grid)} konfigurasi (jobs={args.jobs})...", flush=True)

    rows = joblib.Parallel(n_jobs=args.jobs, verbose=10)(
        joblib.delayed(eval_config)(data, args.model, cfg) for cfg in grid
    )
    rows.sort(key=lambda r: (-r["valid_acc"], -r["loc_iou50"], r["wide_rate"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"\nHasil disimpan ke {out}. Top 10 konfigurasi:")
    for r in rows[:10]:
        print(r)


if __name__ == "__main__":
    main()