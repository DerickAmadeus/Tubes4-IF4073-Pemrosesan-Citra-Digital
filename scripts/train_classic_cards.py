"""Training metode klasik kartu (train set saja; valid set hanya untuk evaluasi/tuning).

Contoh: uv run scripts/train_classic_cards.py
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src.classic.cards.card_detection import detect_card
from src.classic.cards.features import extract_corner_features
from src.classic.cards.recognizer import (
    RANKS,
    SUITS,
    CardsClassicRecognizer,
    parse_card_label,
)
from src.common.dataset import load_split, read_image


def build_features(samples, classes):
    rank_to_id = {r: i for i, r in enumerate(RANKS)}
    suit_to_id = {s: i for i, s in enumerate(SUITS)}

    X_rank, y_rank = [], []
    X_suit, y_suit = [], []
    detected = 0

    for i, s in enumerate(samples, 1):
        img = read_image(s.image_path)
        det = detect_card(img)
        if det is None:
            continue
        detected += 1

        rank_str, suit_str = parse_card_label(classes[s.class_id])
        r_id = rank_to_id[rank_str]
        s_id = suit_to_id[suit_str]

        # Ambil fitur dari kedua pojok (kiri-atas & kanan-bawah) 
        for corner in (det.corner, det.corner_alt):
            f_rank, f_suit, _, _ = extract_corner_features(corner)
            X_rank.append(f_rank)
            y_rank.append(r_id)
            X_suit.append(f_suit)
            y_suit.append(s_id)

        if i % 500 == 0 or i == len(samples):
            print(f"  ekstraksi train: {i}/{len(samples)} (terdeteksi={detected})", flush=True)

    return (
        np.array(X_rank, dtype=np.float32),
        np.array(y_rank, dtype=np.int64),
        np.array(X_suit, dtype=np.int64),
        np.array(X_suit_list := X_suit, dtype=np.float32),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank-C", type=float, default=5.0)
    ap.add_argument("--suit-C", type=float, default=5.0)
    ap.add_argument("--no-both-corners", action="store_true", help="hanya pakai pojok kiri-atas saat inferensi")
    ap.add_argument("--out", default=str(config.CARDS_CLASSIC_MODEL))
    args = ap.parse_args()

    t0 = time.time()
    classes = config.CARDS_CLASSES
    train = load_split(config.CARDS_DIR, "train")
    valid = load_split(config.CARDS_DIR, "valid")
    print(f"train={len(train)} valid={len(valid)}")

    print("[1/3] ekstraksi fitur pojok dari train set")
    rank_to_id = {r: i for i, r in enumerate(RANKS)}
    suit_to_id = {s: i for i, s in enumerate(SUITS)}
    X_rank, y_rank, X_suit, y_suit = [], [], [], []
    detected = 0

    for i, s in enumerate(train, 1):
        img = read_image(s.image_path)
        det = detect_card(img)
        if det is None:
            continue
        detected += 1

        rank_str, suit_str = parse_card_label(classes[s.class_id])
        r_id, s_id = rank_to_id[rank_str], suit_to_id[suit_str]
        for corner in (det.corner, det.corner_alt):
            f_rank, f_suit, _, _ = extract_corner_features(corner)
            X_rank.append(f_rank)
            y_rank.append(r_id)
            X_suit.append(f_suit)
            y_suit.append(s_id)

        if i % 500 == 0 or i == len(train):
            print(f"  {i}/{len(train)} citra diproses (terdeteksi={detected})", flush=True)

    X_rank, y_rank = np.array(X_rank), np.array(y_rank)
    X_suit, y_suit = np.array(X_suit), np.array(y_suit)
    print(f"  fitur rank={X_rank.shape}, fitur suit={X_suit.shape}", flush=True)

    print("[2/3] training SVM RBF untuk Rank (13 kelas) dan Suit (4 kelas)")
    warnings.filterwarnings("ignore", message=".*probability.*", category=FutureWarning)
    rank_clf = make_pipeline(
        StandardScaler(),
        SVC(C=args.rank_C, kernel="rbf", gamma="scale", probability=True, random_state=0),
    ).fit(X_rank, y_rank)

    suit_clf = make_pipeline(
        StandardScaler(),
        SVC(C=args.suit_C, kernel="rbf", gamma="scale", probability=True, random_state=0),
    ).fit(X_suit, y_suit)

    rec = CardsClassicRecognizer(
        rank_clf,
        suit_clf,
        classes=classes,
        use_both_corners=not args.no_both_corners,
    )

    print("[3/3] evaluasi pada valid set")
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
    print(f"  52-class accuracy: {correct / n_val:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec.save(out)
    print(f"model disimpan ke {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()