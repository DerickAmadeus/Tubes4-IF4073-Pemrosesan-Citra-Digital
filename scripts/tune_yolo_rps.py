"""Tuning YOLO RPS: latih beberapa varian, bandingkan di valid set (bukan test).

Hasil: results/rps/yolo/tuning.csv
Contoh: uv run scripts/tune_yolo_rps.py
"""

import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluate import select_yolo_conf  # noqa: E402

from src import config  # noqa: E402
from src.common.dataset import load_split  # noqa: E402
from src.yolo.detector import YoloRecognizer  # noqa: E402

# nama -> (batch, argumen train_yolo.py); batch 4 untuk model/citra besar agar muat di VRAM 4 GB
VARIANTS = {
    "s_832": (4, ["--imgsz", "832"]),
    "m_640": (4, ["--model", "yolo11m.pt"]),
    "26s_640": (8, ["--model", "yolo26s.pt"]),
    "s_640_e150": (8, ["--epochs", "150", "--patience", "40"]),
    "s_640_aug": (8, ["--set", "degrees=10", "mixup=0.1", "scale=0.6"]),
    # putaran 2: lanjut dari model final v2 (YOLO26s), dan gabungan setting terbaik putaran 1
    "26s_ft_best": (8, ["--model", "rps_yolo26s_v2.pt"]),  # salinan model final v2 di pretrained/
    "26s_aug_e150": (8, ["--model", "yolo26s.pt", "--epochs", "150", "--patience", "40",
                         "--set", "degrees=10", "mixup=0.1", "scale=0.6"]),
}
OUT_CSV = config.RESULTS_DIR / "rps" / "yolo" / "tuning.csv"
FIELDS = ["name", "args", "batch", "imgsz", "valid_acc", "valid_conf", "valid_mAP50", "valid_mAP50-95", "weights"]


def train(name, extra, batch):
    cmd = [sys.executable, str(ROOT / "scripts" / "train_yolo.py"), "--task", "rps", "--device", "0",
           "--name", f"tune_{name}", "--out", "none", "--batch", str(batch), "--workers", "2", *extra]
    log = config.RESULTS_DIR / "yolo_runs" / f"tune_{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode == 0


def score(weights, imgsz):
    rec = YoloRecognizer(weights, device=0, imgsz=imgsz)
    conf, acc = select_yolo_conf(rec, load_split(config.RPS_DIR, "valid"), len(config.RPS_CLASSES))
    m = rec.model.val(data=str(config.RPS_DATA_YAML), split="val", imgsz=imgsz, device=0, plots=False,
                      verbose=False, project=str(config.RESULTS_DIR / "yolo_runs"), name="tune_val", exist_ok=True)
    return acc, conf, float(m.box.map50), float(m.box.map)


def append(row):
    new = not OUT_CSV.exists()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(row, flush=True)


def main():
    done = set()
    if OUT_CSV.exists():
        done = {r["name"] for r in csv.DictReader(open(OUT_CSV))}
    if "baseline" not in done:
        acc, conf, m50, m = score(config.RPS_YOLO_MODEL, 640)
        append(dict(name="baseline", args="yolo11s 640 e100", batch=8, imgsz=640, valid_acc=acc, valid_conf=conf,
                    **{"valid_mAP50": m50, "valid_mAP50-95": m}, weights=str(config.RPS_YOLO_MODEL)))

    for name, (batch, extra) in VARIANTS.items():
        if name in done:
            continue
        imgsz = int(extra[extra.index("--imgsz") + 1]) if "--imgsz" in extra else 640
        ok = train(name, extra, batch)
        if not ok:  # kemungkinan kehabisan VRAM: ulang dengan batch lebih kecil
            batch //= 2
            ok = train(name, extra, batch)
        weights = config.RESULTS_DIR / "yolo_runs" / f"tune_{name}" / "weights" / "best.pt"
        if not ok or not weights.exists():
            append(dict(name=name, args=" ".join(extra), batch=batch, imgsz=imgsz, valid_acc="GAGAL"))
            continue
        acc, conf, m50, m = score(weights, imgsz)
        append(dict(name=name, args=" ".join(extra), batch=batch, imgsz=imgsz, valid_acc=acc, valid_conf=conf,
                    **{"valid_mAP50": m50, "valid_mAP50-95": m}, weights=str(weights)))


if __name__ == "__main__":
    main()
