"""Training metode klasik kartu (train set saja; valid set hanya untuk evaluasi/tuning).

Default = konfigurasi final hasil tuning di valid set (lihat results/cards/classic/eksperimen_valid.md).
Contoh: uv run scripts/train_classic_cards.py
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src.classic.cards import card_detection as cd
from src.classic.cards.features import corner_quality, extract_corner_features
from src.classic.cards.recognizer import RANKS, SUITS, CardsClassicRecognizer, parse_card_label
from src.common.dataset import load_split, read_image


def corner_crop(warped: np.ndarray, dx: int = 0, dy: int = 0, s: float = 1.0) -> np.ndarray:
    """Crop pojok kiri-atas kartu hasil warp, bisa digeser (dx, dy piksel) dan diskalakan (s) untuk augmentasi."""
    x1, y1 = cd.CORNER_X1 + dx, cd.CORNER_Y1 + dy
    w = round((cd.CORNER_X2 - cd.CORNER_X1) * s)
    h = round((cd.CORNER_Y2 - cd.CORNER_Y1) * s)
    return warped[max(0, y1):y1 + h, max(0, x1):x1 + w]


def aug_params(rng, n: int) -> list[tuple[int, int, float]]:
    # meniru warp yang sedikit meleset: geser -2..4 piksel, skala 0.9-1.15
    return [(int(rng.integers(-2, 5)), int(rng.integers(-2, 5)), float(rng.uniform(0.9, 1.15))) for _ in range(n)]


def make_svc(X, C: float, gamma_mult: float = 1.0):
    """SVM RBF (probability) dengan gamma = gamma_mult x nilai gamma='scale'."""
    scaler = StandardScaler().fit(X)
    gamma = gamma_mult / (X.shape[1] * scaler.transform(X).var())
    return make_pipeline(scaler, SVC(C=C, kernel="rbf", gamma=gamma, probability=True, random_state=0))


def _warped_pair(path, det_params):
    det = cd.detect_card(read_image(path), **det_params)
    return None if det is None else (det.warped, cv2.rotate(det.warped, cv2.ROTATE_180))


def _features(crop):
    f_rank, f_suit, _, _ = extract_corner_features(crop)
    return f_rank, f_suit, corner_quality(crop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank-C", type=float, default=30.0)
    ap.add_argument("--rank-gamma", type=float, default=1.0, help="kelipatan gamma='scale'")
    ap.add_argument("--suit-C", type=float, default=5.0)
    ap.add_argument("--aug", type=int, default=1, help="salinan augmentasi geser/skala per pojok train")
    ap.add_argument("--q-min", type=float, default=0.0, help="buang pojok train dengan kualitas di bawah ini")
    ap.add_argument("--fusion", choices=["avg", "prod", "maxconf", "quality"], default="quality")
    ap.add_argument("--refine", action=argparse.BooleanOptionalAction, default=True, help="warp tahap kedua")
    ap.add_argument("--aspect-max", type=float, default=1.9)
    ap.add_argument("--min-rect", type=float, default=0.80)
    ap.add_argument("--fb-rect", type=float, default=0.68)
    ap.add_argument("--no-both-corners", action="store_true", help="hanya pakai pojok kiri-atas saat inferensi")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=str(config.CARDS_CLASSIC_MODEL))
    args = ap.parse_args()
    det_params = dict(refine=args.refine, aspect_max=args.aspect_max, min_rect=args.min_rect, fb_rect=args.fb_rect)

    t0 = time.time()
    classes = config.CARDS_CLASSES
    train = load_split(config.CARDS_DIR, "train")
    valid = load_split(config.CARDS_DIR, "valid")
    print(f"train={len(train)} valid={len(valid)} | deteksi {det_params}")

    print("[1/3] deteksi kartu + ekstraksi fitur pojok dari train set", flush=True)
    pairs = joblib.Parallel(n_jobs=args.jobs, batch_size=16)(
        joblib.delayed(_warped_pair)(s.image_path, det_params) for s in train)
    rng = np.random.default_rng(args.seed)
    crops, y_rank, y_suit, is_orig = [], [], [], []
    for s, pair in zip(train, pairs):
        if pair is None:
            continue
        rank_str, suit_str = parse_card_label(classes[s.class_id])
        for warped in pair:  # pojok kiri-atas & kanan-bawah (diputar 180°)
            for k, p in enumerate([(0, 0, 1.0)] + aug_params(rng, args.aug)):
                crops.append(corner_crop(warped, *p))
                y_rank.append(RANKS.index(rank_str))
                y_suit.append(SUITS.index(suit_str))
                is_orig.append(k == 0)
    feats = joblib.Parallel(n_jobs=args.jobs, batch_size=256)(joblib.delayed(_features)(c) for c in crops)
    X_rank, X_suit, q = (np.array(v) for v in zip(*feats))
    # filter kualitas memakai kualitas pojok asli (salinan augmentasi ikut pojok asalnya)
    q = np.repeat(q[np.array(is_orig)], args.aug + 1)
    keep = q >= args.q_min
    y_rank, y_suit = np.array(y_rank)[keep], np.array(y_suit)[keep]
    X_rank, X_suit = X_rank[keep], X_suit[keep]
    n_det = sum(p is not None for p in pairs)
    print(f"  terdeteksi {n_det}/{len(train)}, sampel pojok {len(y_rank)} (aug={args.aug}, q_min={args.q_min})")

    print("[2/3] training SVM RBF untuk Rank (13 kelas) dan Suit (4 kelas)", flush=True)
    warnings.filterwarnings("ignore", message=".*probability.*", category=FutureWarning)
    rank_clf = make_svc(X_rank, args.rank_C, args.rank_gamma).fit(X_rank, y_rank)
    suit_clf = make_svc(X_suit, args.suit_C).fit(X_suit, y_suit)
    rec = CardsClassicRecognizer(rank_clf, suit_clf, classes=classes, use_both_corners=not args.no_both_corners,
                                 fusion=args.fusion, det_params=det_params)

    print("[3/3] evaluasi pada valid set", flush=True)
    correct = det_ok = rank_ok = suit_ok = 0
    for s in valid:
        res = rec.predict(read_image(s.image_path))
        if res.class_id >= 0:
            det_ok += 1
            gt_r, gt_s = parse_card_label(classes[s.class_id])
            pr_r, pr_s = parse_card_label(res.label)
            rank_ok += pr_r == gt_r
            suit_ok += pr_s == gt_s
            correct += res.class_id == s.class_id

    n_val = len(valid)
    print(f"  deteksi berhasil : {det_ok}/{n_val} ({det_ok / n_val:.3f})")
    print(f"  rank accuracy    : {rank_ok / n_val:.3f}")
    print(f"  suit accuracy    : {suit_ok / n_val:.3f}")
    print(f"  52-class accuracy: {correct / n_val:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec.save(out)
    print(f"model disimpan ke {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
