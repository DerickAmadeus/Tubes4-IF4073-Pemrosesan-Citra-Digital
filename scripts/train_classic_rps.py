"""Training metode klasik RPS (train set saja; valid set hanya untuk laporan/pemilihan parameter).

Contoh: uv run scripts/train_classic_rps.py
"""

import argparse
import random
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from src import config
from src.classic.rps.detector import HandDetector
from src.classic.rps.features import candidate_features, crop_square, iou, square_box, window_features
from src.classic.rps.recognizer import BG, RerankerEnsemble, RPSClassicRecognizer, preprocess
from src.common.dataset import load_split, read_image, yolo_to_xyxy


def load_prepped(split):
    data = []
    for s in load_split(config.RPS_DIR, split):
        img, _ = preprocess(read_image(s.image_path))
        h, w = img.shape[:2]
        data.append((img, s.class_id, square_box(yolo_to_xyxy(s.bbox, w, h)), s.image_path))
    return data


def jitter(rng, box, s_rng, t_rng):
    x1, y1, x2, y2 = box
    side = (x2 - x1) * rng.uniform(*s_rng)
    cx = (x1 + x2) / 2 + rng.uniform(-t_rng, t_rng) * (x2 - x1)
    cy = (y1 + y2) / 2 + rng.uniform(-t_rng, t_rng) * (x2 - x1)
    return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)


def fit_detector(pos, neg, C):
    X = np.vstack(pos + neg)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    clf = LinearSVC(C=C, max_iter=20000).fit(X, y)
    return HandDetector(clf.coef_[0].astype(np.float64), clf.intercept_[0])


def detector_recall(det, data, k):
    hits1 = hitk = 0
    for img, _, gt, _ in data:
        ious = [iou(d.box, gt) for d in det.detect(img, top_k=k, nms_iou=0.5)]
        hits1 += ious[0] >= 0.5
        hitk += max(ious) >= 0.5
    return hits1 / len(data), hitk / len(data)


def train_detector(train, valid, rounds, C, top_k, hard_per_image, rng):
    pos, neg = [], []
    for img, _, gt, _ in train:
        for box in [gt] + [jitter(rng, gt, (0.9, 1.1), 0.08) for _ in range(3)]:
            p = crop_square(img, box)
            pos += [window_features(p), window_features(cv2.flip(p, 1))]
        h, w = img.shape[:2]
        n = 0
        while n < 15:
            side = min(h, w) * rng.uniform(0.15, 1.0)
            x1, y1 = rng.uniform(0, w - side), rng.uniform(0, h - side)
            box = (x1, y1, x1 + side, y1 + side)
            if iou(box, gt) < 0.3:
                neg.append(window_features(crop_square(img, box)))
                n += 1
    det = fit_detector(pos, neg, C)

    # hard negative mining: jendela salah berskor tinggi ditambahkan sebagai negatif
    for r in range(1, rounds + 1):
        hard = []
        for img, _, gt, _ in train:
            boxes, scores = det.all_windows(img)
            k = 0
            for i in np.argsort(-scores)[:200]:
                if scores[i] < -1:
                    break
                if iou(boxes[i], gt) < 0.3:
                    hard.append(window_features(crop_square(img, boxes[i])))
                    k += 1
                    if k == hard_per_image:
                        break
        neg += hard
        det = fit_detector(pos, neg, C)
        r1, rk = detector_recall(det, valid, top_k)
        print(f"  mining {r}: +{len(hard)} negatif | valid recall@1={r1:.3f} recall@{top_k}={rk:.3f}", flush=True)
    return det


def train_reranker(train, cands, C, n_pca, n_bg, rng):
    X, y = [], []
    for (img, c, gt, _), dets in zip(train, cands):
        hand_boxes = [gt] + [jitter(rng, gt, (0.85, 1.15), 0.1) for _ in range(3)]
        bg_boxes = []
        for d in dets:
            v = iou(d.box, gt)
            if v >= 0.5:
                hand_boxes.append(d.box)
            elif v < 0.3:
                bg_boxes.append(d.box)
        for box in hand_boxes:
            for flip in (False, True):
                X.append(candidate_features(img, box, flip))
                y.append(c)
        for box in rng.sample(bg_boxes, min(n_bg, len(bg_boxes))):
            X.append(candidate_features(img, box, rng.random() < 0.5))
            y.append(BG)
    X, y = np.array(X), np.array(y)
    print(f"  data re-ranker: {X.shape}, per kelas {np.bincount(y)}", flush=True)
    # probability=True (Platt + pairwise coupling) dipilih di valid: ranking kandidat jauh lebih baik
    # daripada CalibratedClassifierCV one-vs-rest (lokalisasi 0.688 vs 0.594)
    warnings.filterwarnings("ignore", message=".*probability.*", category=FutureWarning)
    svm = SVC(C=C, kernel="rbf", gamma="scale", probability=True, random_state=0)
    return make_pipeline(StandardScaler(), PCA(n_pca, random_state=0), svm).fit(X, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mining-rounds", type=int, default=4)
    ap.add_argument("--det-C", type=float, default=0.01)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--rerank-C", type=float, default=3.0)
    ap.add_argument("--pca", type=int, default=128)
    ap.add_argument("--bg-per-image", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hard-per-image", type=int, default=8)
    ap.add_argument("--ensemble", type=int, default=1, help="jumlah re-ranker (seed sampling berbeda)")
    ap.add_argument("--no-tta", action="store_true", help="matikan flip TTA saat inferensi")
    ap.add_argument("--reuse-detector", nargs="?", const=str(config.RPS_CLASSIC_MODEL), default=None,
                    metavar="MODEL", help="pakai detektor dari model tersimpan")
    ap.add_argument("--out", default=str(config.RPS_CLASSIC_MODEL))
    args = ap.parse_args()

    t0 = time.time()
    train, valid = load_prepped("train"), load_prepped("valid")
    print(f"train={len(train)} valid={len(valid)}")

    print("[1/3] detektor tangan (HOG + SVM linear)")
    if args.reuse_detector:
        det = RPSClassicRecognizer.load(args.reuse_detector).detector
        print(f"  memakai detektor dari {args.reuse_detector}")
    else:
        det = train_detector(train, valid, args.mining_rounds, args.det_C, args.top_k, args.hard_per_image,
                             random.Random(args.seed))

    print("[2/3] re-ranker (SVM RBF, 4 kelas)")
    cands = [det.detect(img, top_k=args.top_k, nms_iou=0.5) for img, _, _, _ in train]
    rerankers = [
        train_reranker(train, cands, args.rerank_C, args.pca, args.bg_per_image, random.Random(args.seed + 1 + i))
        for i in range(args.ensemble)
    ]
    reranker = rerankers[0] if args.ensemble == 1 else RerankerEnsemble(rerankers)
    rec = RPSClassicRecognizer(det, reranker, top_k=args.top_k, tta=not args.no_tta)

    print("[3/3] evaluasi valid")
    correct = 0
    for _, c, _, path in valid:
        correct += rec.predict(read_image(path)).class_id == c
    print(f"  valid accuracy = {correct / len(valid):.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec.save(out)
    print(f"model disimpan ke {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
