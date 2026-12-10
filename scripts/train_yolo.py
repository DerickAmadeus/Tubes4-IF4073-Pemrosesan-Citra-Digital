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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TASKS, default="rps")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)  # batch 16 kehabisan VRAM di GPU 4 GB
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    data_yaml, out_path, fliplr = TASKS[args.task]
    model = YOLO(str(config.MODELS_DIR / "yolo" / "pretrained" / args.model))
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        fliplr=fliplr,
        seed=0,
        deterministic=True,
        project=str(config.RESULTS_DIR / "yolo_runs"),
        name=args.task,
        exist_ok=True,
        workers=4,
    )
    best = Path(model.trainer.best)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, out_path)
    print(f"best.pt disalin ke {out_path}")


if __name__ == "__main__":
    main()
