"""Fine-tuning YOLO pretrained (COCO) pada train set.

Valid set hanya dipakai Ultralytics untuk memilih checkpoint terbaik (best.pt).
Contoh: uv run scripts/train_yolo.py --task rps
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO

from src import config

TASKS = {
    "rps": (config.RPS_DATA_YAML, config.RPS_YOLO_MODEL, 0.5),
    "cards": (config.CARDS_DATA_YAML, config.CARDS_YOLO_MODEL, 0.0),  # flip merusak simbol kartu
}


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TASKS, default="rps")
    ap.add_argument("--model", default="yolo11s.pt", help="nama bobot pretrained atau path .pt")
    ap.add_argument("--data", default=None, help="data.yaml lain, mis. data/playing-cards-occ/data.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)  # batch 16 kehabisan VRAM di GPU 4 GB
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=4)  # tiap worker ~600 MB RAM
    ap.add_argument("--name", default=None, help="nama folder run (default: nama task)")
    ap.add_argument("--out", default=None, help="tujuan salinan best.pt; 'none' = tidak disalin")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="argumen train Ultralytics lain")
    args = ap.parse_args()

    data_yaml, out_path, fliplr = TASKS[args.task]
    data_yaml = args.data or data_yaml
    extra = {k: parse_value(v) for k, v in (s.split("=", 1) for s in args.set)}
    src = Path(args.model)  # path bobot yang ada (mis. lanjut dari model final) atau nama bobot pretrained
    model = YOLO(str(src if src.exists() else config.MODELS_DIR / "yolo" / "pretrained" / args.model))
    model.train(
        **{
            "data": str(data_yaml),
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "patience": args.patience,
            "device": args.device,
            "fliplr": fliplr,
            "seed": 0,
            "deterministic": True,
            "project": str(config.RESULTS_DIR / "yolo_runs"),
            "name": args.name or args.task,
            "exist_ok": True,
            "workers": args.workers,
            **extra,
        }
    )
    best = Path(model.trainer.best)
    if args.out != "none":
        out_path = Path(args.out) if args.out else out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, out_path)
        print(f"best.pt disalin ke {out_path}")


if __name__ == "__main__":
    main()
