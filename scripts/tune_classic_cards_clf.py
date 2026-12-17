"""Tuning classifier Rank/Suit metode klasik kartu di valid set (bukan test).

Deteksi kartu dijalankan sekali per varian detektor; pita pojok kartu hasil warp di-cache sehingga
fusi dua pojok, filter pojok latih, augmentasi geser/skala, dan hyperparameter SVM bisa dibandingkan cepat.

Hasil: results/cards/classic/tuning_clf.csv
Contoh: uv run scripts/tune_classic_cards_clf.py --stage fusion
"""

import argparse
import csv
import itertools
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from src import config  # noqa: E402
from src.classic.cards import card_detection as cd  # noqa: E402
from src.classic.cards.features import corner_quality, extract_corner_features  # noqa: E402
from src.classic.cards.recognizer import RANKS, SUITS, CardsClassicRecognizer, fuse_corners  # noqa: E402
from src.common.dataset import load_split, read_image  # noqa: E402

BAND_H, BAND_W = 120, 56  # pita pojok dari kartu 200x300, cukup untuk crop yang digeser / diperbesar
FUSIONS = ["avg", "prod", "maxconf", "quality"]
OUT_CSV = config.RESULTS_DIR / "cards" / "classic" / "tuning_clf.csv"


def _bands(path, refine: bool):
    det = cd.detect_card(read_image(path), refine=refine)
    if det is None:
        return None
    rot = cv2.rotate(det.warped, cv2.ROTATE_180)
    return np.stack([det.warped[:BAND_H, :BAND_W], rot[:BAND_H, :BAND_W]])


def build_cache(refine: bool, jobs: int):
    path = ROOT / ".cache" / f"cards_bands_{'refine' if refine else 'base'}.joblib"
    if path.exists():
        return joblib.load(path)
    data = {}
    for split in ("train", "valid"):
        samples = load_split(config.CARDS_DIR, split)
        bands = joblib.Parallel(n_jobs=jobs, batch_size=16)(
            joblib.delayed(_bands)(s.image_path, refine) for s in samples)
        data[split] = dict(labels=np.array([s.class_id for s in samples]), bands=bands)
        print(f"  {split}: {sum(b is not None for b in bands)}/{len(samples)} terdeteksi", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(data, path)
    return data


def crop(band, dx=0, dy=0, s=1.0):
    x1, y1 = cd.CORNER_X1 + dx, cd.CORNER_Y1 + dy
    w = round((cd.CORNER_X2 - cd.CORNER_X1) * s)
    h = round((cd.CORNER_Y2 - cd.CORNER_Y1) * s)
    return band[max(0, y1):y1 + h, max(0, x1):x1 + w]


def _corner_feats(corner):
    f_rank, f_suit, _, _ = extract_corner_features(corner)
    return f_rank, f_suit, corner_quality(corner)


def train_features(data, aug: int, seed: int, jobs: int):
    """Fitur tiap pojok train + `aug` salinan yang digeser/diskalakan acak."""
    rng = np.random.default_rng(seed)
    classes = config.CARDS_CLASSES
    crops, ranks, suits = [], [], []
    for lbl, b in zip(data["labels"], data["bands"]):
        if b is None:
            continue
        r, s = classes[lbl][:-1], classes[lbl][-1]
        for band in b:
            params = [(0, 0, 1.0)] + [(int(rng.integers(-2, 5)), int(rng.integers(-2, 5)), float(rng.uniform(0.9, 1.15)))
                                      for _ in range(aug)]
            for p in params:
                crops.append(crop(band, *p))
                ranks.append(RANKS.index(r))
                suits.append(SUITS.index(s))
    feats = joblib.Parallel(n_jobs=jobs, batch_size=256)(joblib.delayed(_corner_feats)(c) for c in crops)
    fr, fs, q = zip(*feats)
    # pojok asli (bukan augmentasi) ditandai supaya filter kualitas memakai kualitas pojok aslinya
    orig = np.array([i % (aug + 1) == 0 for i in range(len(crops))])
    q = np.array(q)
    q_orig = np.repeat(q[orig], aug + 1)
    return dict(rank=np.array(fr), suit=np.array(fs), y_rank=np.array(ranks), y_suit=np.array(suits), q=q_orig)


def valid_features(data, jobs: int):
    idx = [i for i, b in enumerate(data["bands"]) if b is not None]
    crops = [crop(band) for i in idx for band in data["bands"][i]]
    feats = joblib.Parallel(n_jobs=jobs, batch_size=256)(joblib.delayed(_corner_feats)(c) for c in crops)
    fr, fs, q = zip(*feats)
    n = len(idx)
    return dict(idx=np.array(idx), labels=data["labels"], n_total=len(data["labels"]),
                rank=np.array(fr).reshape(n, 2, -1), suit=np.array(fs).reshape(n, 2, -1),
                q=np.array(q).reshape(n, 2))


def score(va, p_rank, p_suit, fusion):
    """Akurasi 52 kelas di seluruh valid (tidak terdeteksi = salah), plus akurasi bersyarat terdeteksi."""
    classes = config.CARDS_CLASSES
    ok = rank_ok = suit_ok = 0
    for j, i in enumerate(va["idx"]):
        pr, ps = fuse_corners(p_rank[j], p_suit[j], va["q"][j], fusion)
        gt = classes[va["labels"][i]]
        r_ok, s_ok = RANKS[int(pr.argmax())] == gt[:-1], SUITS[int(ps.argmax())] == gt[-1]
        rank_ok += r_ok
        suit_ok += s_ok
        ok += r_ok and s_ok
    n = len(va["idx"])
    return dict(valid_acc=round(ok / va["n_total"], 4), cond_acc=round(ok / n, 4),
                rank_acc=round(rank_ok / n, 4), suit_acc=round(suit_ok / n, 4))


def _svc(X, C, gamma_mult):
    scaler = StandardScaler().fit(X)
    gamma = gamma_mult / (X.shape[1] * scaler.transform(X).var())  # gamma_mult 1 = gamma="scale"
    return make_pipeline(scaler, SVC(C=C, gamma=gamma, probability=True, random_state=0))


def fit_eval(tr, va, rank_C, rank_g, suit_C, q_min, tag):
    warnings.filterwarnings("ignore")
    t = time.time()
    keep = tr["q"] >= q_min
    rank_clf = _svc(tr["rank"][keep], rank_C, rank_g).fit(tr["rank"][keep], tr["y_rank"][keep])
    suit_clf = _svc(tr["suit"][keep], suit_C, 1.0).fit(tr["suit"][keep], tr["y_suit"][keep])
    n = len(va["idx"])
    p_rank = rank_clf.predict_proba(va["rank"].reshape(2 * n, -1)).reshape(n, 2, -1)
    p_suit = suit_clf.predict_proba(va["suit"].reshape(2 * n, -1)).reshape(n, 2, -1)
    rows = []
    for fusion in FUSIONS:
        rows.append(dict(tag, rank_C=rank_C, rank_gamma=rank_g, suit_C=suit_C, q_min=q_min, fusion=fusion,
                         n_train=int(keep.sum()), **score(va, p_rank, p_suit, fusion), fit_s=round(time.time() - t)))
    return rows


def fit_models(tr, rank_C, rank_g, suit_C, q_min):
    warnings.filterwarnings("ignore")
    keep = tr["q"] >= q_min
    rank_clf = _svc(tr["rank"][keep], rank_C, rank_g).fit(tr["rank"][keep], tr["y_rank"][keep])
    suit_clf = _svc(tr["suit"][keep], suit_C, 1.0).fit(tr["suit"][keep], tr["y_suit"][keep])
    return rank_clf, suit_clf


def _valid_det(path, params):
    det = cd.detect_card(read_image(path), **params)
    if det is None:
        return None
    return [_corner_feats(c) for c in (det.corner, det.corner_alt)]


def eval_detector(samples, params, rank_clf, suit_clf, fusion, jobs):
    """Akurasi valid untuk satu set parameter detect_card (classifier tetap)."""
    res = joblib.Parallel(n_jobs=jobs, batch_size=16)(joblib.delayed(_valid_det)(s.image_path, params) for s in samples)
    idx = [i for i, r in enumerate(res) if r is not None]
    va = dict(idx=np.array(idx), labels=np.array([s.class_id for s in samples]), n_total=len(samples),
              rank=np.array([[c[0] for c in res[i]] for i in idx]), suit=np.array([[c[1] for c in res[i]] for i in idx]),
              q=np.array([[c[2] for c in res[i]] for i in idx]))
    n = len(idx)
    p_rank = rank_clf.predict_proba(va["rank"].reshape(2 * n, -1)).reshape(n, 2, -1)
    p_suit = suit_clf.predict_proba(va["suit"].reshape(2 * n, -1)).reshape(n, 2, -1)
    return dict(det_rate=round(n / len(samples), 4), **score(va, p_rank, p_suit, fusion))


def best_row(out, stages):
    return max((r for r in csv.DictReader(open(out)) if r["stage"] in stages), key=lambda r: float(r["valid_acc"]))


def write(rows, path, mode="a"):
    new = mode == "w" or not path.exists()
    keys = list(rows[0].keys())
    with open(path, mode, newline="") as f:
        w = csv.DictWriter(f, keys)
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fusion", "grid", "aug", "refine", "det"], required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=str(OUT_CSV))
    args = ap.parse_args()
    out = Path(args.out)
    t0 = time.time()

    if args.stage == "det":
        # classifier dari konfigurasi terbaik sejauh ini, lalu variasi parameter deteksi di valid
        best = best_row(out, {"grid", "aug", "refine"})
        refine = best["detector"] == "refine"
        C, g, q, a, fusion = (float(best["rank_C"]), float(best["rank_gamma"]), float(best["q_min"]),
                              int(best["aug"]), best["fusion"])
        print(f"  classifier: detector={best['detector']} aug={a} C={C} gamma={g} q_min={q} fusion={fusion} "
              f"(valid {best['valid_acc']})", flush=True)
        tr = train_features(build_cache(refine, args.jobs)["train"], aug=a, seed=0, jobs=args.jobs)
        rank_clf, suit_clf = fit_models(tr, C, g, 5, q)
        valid = load_split(config.CARDS_DIR, "valid")
        rows = []
        for rf, amax, mr, fr in itertools.product([refine, not refine], [1.68, 1.8, 1.9, 2.0], [0.80, 0.72], [0.68, 0.6]):
            params = dict(refine=rf, aspect_max=amax, min_rect=mr, fb_rect=fr)
            r = dict(stage="det", detector="refine" if rf else "base", aug=a, rank_C=C, rank_gamma=g, suit_C=5,
                     q_min=q, fusion=fusion, aspect_max=amax, min_rect=mr, fb_rect=fr,
                     **eval_detector(valid, params, rank_clf, suit_clf, fusion, args.jobs))
            rows.append(r)
            print(f"  refine={rf} aspect_max={amax} min_rect={mr} fb_rect={fr}: det={r['det_rate']} "
                  f"acc={r['valid_acc']} cond={r['cond_acc']}", flush=True)
        write(rows, out.with_name("tuning_clf_det.csv"), mode="w")
        for r in sorted(rows, key=lambda r: -r["valid_acc"])[:5]:
            print(r)
        print(f"selesai ({time.time() - t0:.0f} s)")
        return

    refine = args.stage == "refine"
    data = build_cache(refine, args.jobs)
    va = valid_features(data["valid"], args.jobs)
    print(f"cache + fitur valid siap ({time.time() - t0:.0f} s); terdeteksi {len(va['idx'])}/{va['n_total']}", flush=True)

    if args.stage == "fusion":
        # classifier model saat ini (tanpa training ulang): hanya cara menggabungkan dua pojok yang diubah
        rec = CardsClassicRecognizer.load(config.CARDS_CLASSIC_MODEL)
        n = len(va["idx"])
        p_rank = rec.rank_clf.predict_proba(va["rank"].reshape(2 * n, -1)).reshape(n, 2, -1)
        p_suit = rec.suit_clf.predict_proba(va["suit"].reshape(2 * n, -1)).reshape(n, 2, -1)
        rows = [dict(stage="fusion", detector="base", aug=0, rank_C=5, rank_gamma=1.0, suit_C=5, q_min=0.0,
                     fusion=f, n_train="model saat ini", **score(va, p_rank, p_suit, f), fit_s=0) for f in FUSIONS]
        for f in FUSIONS:
            q = va["q"]
            print(f"  {f:8s}", score(va, p_rank, p_suit, f))
        print("  kualitas pojok valid: median %.2f, <0.3: %.1f%%" % (np.median(q), 100 * np.mean(q < 0.3)))
        write(rows, out)
        return

    if args.stage == "grid":
        tr = train_features(data["train"], aug=0, seed=0, jobs=args.jobs)
        grid = list(itertools.product([3, 10, 30], [0.5, 1.0, 2.0], [0.0, 0.3, 0.5]))
        tag = dict(stage="grid", detector="base", aug=0)
        res = joblib.Parallel(n_jobs=args.jobs, verbose=5, max_nbytes="1M")(
            joblib.delayed(fit_eval)(tr, va, C, g, 5, q, tag) for C, g, q in grid)
        rows = [r for rs in res for r in rs]
    else:
        # aug / refine: konfigurasi terbaik dari tahap grid, dibaca dari CSV
        best = max((r for r in csv.DictReader(open(out)) if r["stage"] == "grid"), key=lambda r: float(r["valid_acc"]))
        C, g, q = float(best["rank_C"]), float(best["rank_gamma"]), float(best["q_min"])
        print(f"  konfigurasi grid terbaik: C={C} gamma={g} q_min={q} fusion={best['fusion']} acc={best['valid_acc']}")
        # aug 4x tidak dicoba: data 5x lipat membuat training SVM RBF (probability) ~2 jam
        augs = [1, 2] if args.stage == "aug" else [0]
        det_name = "refine" if refine else "base"
        trs = [train_features(data["train"], aug=a, seed=0, jobs=args.jobs) for a in augs]
        res = joblib.Parallel(n_jobs=len(augs), max_nbytes="1M")(
            joblib.delayed(fit_eval)(tr, va, C, g, 5, q, dict(stage=args.stage, detector=det_name, aug=a))
            for a, tr in zip(augs, trs))
        rows = [r for rs in res for r in rs]
    write(rows, out)
    for r in sorted(rows, key=lambda r: -r["valid_acc"])[:8]:
        print(r)
    print(f"selesai ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
