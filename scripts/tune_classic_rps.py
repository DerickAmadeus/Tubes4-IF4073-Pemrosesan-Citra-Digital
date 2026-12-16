"""Grid search re-ranker klasik RPS di valid set (detektor tetap, fitur kandidat di-cache).

Hasil: results/rps/classic/tuning_reranker.csv
Contoh: uv run scripts/tune_classic_rps.py --jobs 8
"""

import argparse
import csv
import itertools
import random
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from src import config  # noqa: E402
from src.classic.rps.features import candidate_features, iou  # noqa: E402
from src.classic.rps.recognizer import BG, RPSClassicRecognizer  # noqa: E402
from train_classic_rps import jitter, load_prepped  # noqa: E402

MAX_K = 50


def build_cache(det, path):
    if path.exists():
        return joblib.load(path)
    rng = random.Random(1)
    train, valid = load_prepped("train"), load_prepped("valid")
    tr = []
    for img, c, gt, _ in train:
        hand_boxes = [gt] + [jitter(rng, gt, (0.85, 1.15), 0.1) for _ in range(3)]
        cands = det.detect(img, top_k=MAX_K, nms_iou=0.5)
        tr.append(dict(
            c=c,
            hand=np.array([[candidate_features(img, b, f) for f in (False, True)] for b in hand_boxes]),
            cand=np.array([[candidate_features(img, d.box, f) for f in (False, True)] for d in cands]),
            iou=np.array([iou(d.box, gt) for d in cands]),
        ))
    va = []
    for img, c, gt, _ in valid:
        cands = det.detect(img, top_k=MAX_K, nms_iou=0.5)
        va.append(dict(c=c, cand=np.array([candidate_features(img, d.box) for d in cands]),
                       iou=np.array([iou(d.box, gt) for d in cands])))
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump((tr, va), path)
    return tr, va


def run_config(tr, va, top_k, C, n_pca, n_bg, seed=1, return_probs=False, gamma_mult=1.0):
    warnings.filterwarnings("ignore")
    rng = random.Random(seed)
    X, y = [], []
    for d in tr:
        hands = list(d["hand"].reshape(-1, d["hand"].shape[-1]))
        ious = d["iou"][:top_k]
        for i in np.where(ious >= 0.5)[0]:
            hands += [d["cand"][i, 0], d["cand"][i, 1]]
        X += hands
        y += [d["c"]] * len(hands)
        bg = list(np.where(ious < 0.3)[0])
        for i in rng.sample(bg, min(n_bg, len(bg))):
            X.append(d["cand"][i, int(rng.random() < 0.5)])
            y.append(BG)
    X, y = np.array(X), np.array(y)
    t = time.time()
    if gamma_mult == 1.0:
        model = make_pipeline(StandardScaler(), PCA(n_pca, random_state=0),
                              SVC(C=C, probability=True, random_state=0)).fit(X, y)
    else:
        # gamma = gamma_mult x nilai gamma="scale" (1 / (n_fitur * var)) pada keluaran PCA
        scaler = StandardScaler().fit(X)
        pca = PCA(n_pca, random_state=0).fit(scaler.transform(X))
        Z = pca.transform(scaler.transform(X))
        svc = SVC(C=C, gamma=gamma_mult / (Z.shape[1] * Z.var()), probability=True, random_state=0).fit(Z, y)
        model = make_pipeline(scaler, pca, svc)
    fit_s = time.time() - t
    probs = [model.predict_proba(d["cand"][:top_k]) for d in va]
    acc, loc = score(probs, va)
    row = dict(top_k=top_k, C=C, pca=n_pca, bg_per_image=n_bg, gamma_mult=gamma_mult, seed=seed, n_train=len(y),
               valid_acc=acc, valid_loc=loc, fit_s=round(fit_s))
    return (row, probs) if return_probs else row


def score(probs, va):
    acc = loc = 0
    for pr, d in zip(probs, va):
        i = int((1 - pr[:, BG]).argmax())
        acc += pr[i, :BG].argmax() == d["c"]
        loc += d["iou"][i] >= 0.5
    return round(acc / len(va), 4), round(loc / len(va), 4)


def seed_study(tr, va, configs, seeds, jobs, out):
    # varians antar seed sampling + ensemble rata-rata probabilitas antar seed
    jobs_list = [(cfg, s) for cfg in configs for s in seeds]
    res = joblib.Parallel(n_jobs=jobs, verbose=10, max_nbytes="100K")(
        joblib.delayed(run_config)(tr, va, *cfg, seed=s, return_probs=True) for cfg, s in jobs_list
    )
    rows = []
    for cfg in configs:
        runs = [r for (c, _), r in zip(jobs_list, res) if c == cfg]
        accs = [r[0]["valid_acc"] for r in runs]
        ens = [np.mean([r[1][i] for r in runs], axis=0) for i in range(len(va))]
        ens_acc, ens_loc = score(ens, va)
        rows.append(dict(top_k=cfg[0], C=cfg[1], pca=cfg[2], bg_per_image=cfg[3],
                         acc_per_seed=" ".join(f"{a:.3f}" for a in accs),
                         acc_mean=round(float(np.mean(accs)), 4), acc_std=round(float(np.std(accs)), 4),
                         ensemble_acc=ens_acc, ensemble_loc=ens_loc))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.RPS_CLASSIC_MODEL), help="model sumber detektor")
    ap.add_argument("--cache", default=str(ROOT / ".cache" / "rps_rerank_cache.joblib"))
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "rps" / "classic" / "tuning_reranker.csv"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--gamma-study", action="store_true",
                    help="konfigurasi v2 dengan gamma 0.5x / 1x / 2x / 4x dari 'scale', 3 seed")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="mode studi seed: evaluasi konfigurasi terbaik pada beberapa seed")
    args = ap.parse_args()

    det = RPSClassicRecognizer.load(args.model).detector
    t = time.time()
    tr, va = build_cache(det, Path(args.cache))
    print(f"cache siap ({time.time() - t:.0f} s)", flush=True)

    if args.gamma_study:
        jobs_list = [(g, s) for g in (0.5, 1.0, 2.0, 4.0) for s in (1, 2, 3)]
        rows = joblib.Parallel(n_jobs=args.jobs, verbose=10, max_nbytes="100K")(
            joblib.delayed(run_config)(tr, va, 50, 3, 128, 25, seed=s, gamma_mult=g) for g, s in jobs_list)
        out = Path(args.out).with_name("tuning_reranker_gamma.csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        for g in (0.5, 1.0, 2.0, 4.0):
            accs = [r["valid_acc"] for r in rows if r["gamma_mult"] == g]
            print(f"gamma x{g}: {' / '.join(f'{a:.3f}' for a in accs)}  rata-rata {np.mean(accs):.4f}")
        return

    if args.seeds:
        configs = [(50, 3, 128, 25), (50, 3, 128, 40), (50, 10, 128, 25), (50, 3, 256, 40), (30, 3, 256, 25)]
        seed_study(tr, va, configs, args.seeds, args.jobs, Path(args.out).with_name("tuning_reranker_seeds.csv"))
        return

    grid = list(itertools.product([20, 30, 50], [1, 3, 10], [128, 256], [25, 40]))
    rows = joblib.Parallel(n_jobs=args.jobs, verbose=10, max_nbytes="100K")(
        joblib.delayed(run_config)(tr, va, k, C, p, b) for k, C, p, b in grid
    )
    rows.sort(key=lambda r: (-r["valid_acc"], -r["valid_loc"]))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows[:10]:
        print(r)


if __name__ == "__main__":
    main()
