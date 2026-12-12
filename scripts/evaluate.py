"""Evaluasi akhir pada test set: accuracy, macro F1, confusion matrix, waktu, mAP (YOLO).

Contoh: uv run scripts/evaluate.py --task rps --method all
"""

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from src import config
from src.common.dataset import load_split, read_image, yolo_to_xyxy
from src.common.metrics import NO_PRED, evaluate
from src.common.visualization import draw_box, plot_confusion_matrix

TASKS = {
    "rps": dict(dir=config.RPS_DIR, yaml=config.RPS_DATA_YAML, classes=config.RPS_CLASSES,
                yolo=config.RPS_YOLO_MODEL),
    "cards": dict(dir=config.CARDS_DIR, yaml=config.CARDS_DATA_YAML, classes=config.CARDS_CLASSES,
                yolo=config.CARDS_YOLO_MODEL),
}


def run_classic(task, samples):
    if task == "rps":
        from src.classic.rps.recognizer import RPSClassicRecognizer
        rec = RPSClassicRecognizer.load(config.RPS_CLASSIC_MODEL)
    else:
        from src.classic.cards.recognizer import CardsClassicRecognizer
        rec = CardsClassicRecognizer.load(config.CARDS_CLASSIC_MODEL)
    rec.predict(read_image(samples[0].image_path))  # warmup
    rows = []
    for s in samples:
        img = read_image(s.image_path)
        t0 = time.perf_counter()
        res = rec.predict(img)
        dt = time.perf_counter() - t0
        rows.append(dict(pred=res.class_id, conf=res.confidence, box=res.box, time=dt))
    return rows, {}


def select_yolo_conf(rec, valid_samples, n_classes):
    # conf threshold dipilih pada valid set: yang memaksimalkan accuracy top-1 -> (conf, accuracy)
    dets = [rec.detect(read_image(s.image_path), conf=0.001) for s in valid_samples]
    y = [s.class_id for s in valid_samples]
    best = None
    for conf in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
        pred = [next((d.class_id for d in ds if d.conf >= conf), NO_PRED) for ds in dets]
        acc = evaluate(y, pred, n_classes)["accuracy"]
        if best is None or acc > best[1]:
            best = (conf, acc)
    return best


def run_yolo(task, samples, device):
    from src.yolo.detector import YoloRecognizer

    t = TASKS[task]
    rec = YoloRecognizer(t["yolo"], device=device)
    rec.conf, _ = select_yolo_conf(rec, load_split(t["dir"], "valid"), len(t["classes"]))
    rec.warmup()
    rows = []
    for s in samples:
        img = read_image(s.image_path)
        t0 = time.perf_counter()
        dets = rec.detect(img)
        dt = time.perf_counter() - t0
        top = dets[0] if dets else None
        rows.append(dict(pred=top.class_id if top else NO_PRED, conf=top.conf if top else 0.0,
                         box=top.box if top else None, time=dt))

    # mAP standar Ultralytics pada test set (semua deteksi, tanpa batasan 1 per citra)
    m = rec.model.val(data=str(t["yaml"]), split="test", imgsz=rec.imgsz, device=device,
                      plots=False, verbose=False, project=str(config.RESULTS_DIR / "yolo_runs"),
                      name=f"{task}_test", exist_ok=True)
    extra = {"conf_threshold": rec.conf, "iou_threshold": rec.iou,
             "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}
    return rows, extra


def save_examples(samples, rows, classes, out_dir, n=6):
    for kind, cond in [("benar", lambda s, r: r["pred"] == s.class_id),
                       ("salah", lambda s, r: r["pred"] != s.class_id)]:
        d = out_dir / f"contoh_{kind}"
        shutil.rmtree(d, ignore_errors=True)  # buang contoh dari run sebelumnya
        d.mkdir(parents=True)
        picked = [(s, r) for s, r in zip(samples, rows) if cond(s, r)]
        if kind == "benar":
            picked = picked[:n]  # semua prediksi salah disimpan untuk analisis
        for s, r in picked:
            img = read_image(s.image_path)
            h, w = img.shape[:2]
            img = draw_box(img, yolo_to_xyxy(s.bbox, w, h), f"GT: {classes[s.class_id]}", (200, 120, 0), label_below=True)
            if r["box"] is not None:
                lbl = classes[r["pred"]] if r["pred"] != NO_PRED else "?"
                img = draw_box(img, r["box"], f"{lbl} {r['conf']:.2f}", (0, 170, 0) if kind == "benar" else (0, 0, 220))
            cv2.imwrite(str(d / s.image_path.name), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TASKS, default="rps")
    ap.add_argument("--method", choices=["classic", "yolo", "all"], default="all")
    ap.add_argument("--device", default=None, help="device YOLO, mis. 0 atau cpu")
    args = ap.parse_args()

    t = TASKS[args.task]
    classes = t["classes"]
    samples = load_split(t["dir"], "test")
    y_true = [s.class_id for s in samples]
    methods = ["classic", "yolo"] if args.method == "all" else [args.method]

    for method in methods:
        rows, extra = run_classic(args.task, samples) if method == "classic" else run_yolo(args.task, samples, args.device)
        res = evaluate(y_true, [r["pred"] for r in rows], len(classes))
        times = np.array([r["time"] for r in rows]) * 1000

        out_dir = config.RESULTS_DIR / args.task / method
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "n_test": len(samples),
            "accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "n_tidak_terdeteksi": res["n_no_pred"],
            "waktu_ms_mean": float(times.mean()),
            "waktu_ms_median": float(np.median(times)),
            **extra,
        }
        (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
        plot_confusion_matrix(res["confusion_matrix"], classes, f"{args.task} - {method}",
                              out_dir / "confusion_matrix.png")
        with open(out_dir / "predictions.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["filename", "gt", "pred", "conf", "time_ms"])
            for s, r in zip(samples, rows):
                pred = classes[r["pred"]] if r["pred"] != NO_PRED else "tidak_terdeteksi"
                wr.writerow([s.image_path.name, classes[s.class_id], pred, f"{r['conf']:.4f}", f"{r['time'] * 1000:.1f}"])
        save_examples(samples, rows, classes, out_dir)

        print(f"\n== {args.task} / {method} ==")
        for k, v in summary.items():
            print(f"{k:20s}: {v:.4f}" if isinstance(v, float) else f"{k:20s}: {v}")
        print("confusion matrix (kolom terakhir = tidak terdeteksi):")
        print(res["confusion_matrix"])


if __name__ == "__main__":
    main()
