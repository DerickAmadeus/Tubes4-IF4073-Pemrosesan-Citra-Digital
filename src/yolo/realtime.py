"""Deteksi real-time YOLO dari webcam (bonus). Tekan q / Esc untuk keluar.

Contoh: uv run python -m src.yolo.realtime --task rps --record results/rps/realtime.mp4
"""

import argparse
import time

import cv2

from src import config
from src.common.visualization import draw_box

from .detector import YoloRecognizer

WEIGHTS = {"rps": config.RPS_YOLO_MODEL, "cards": config.CARDS_YOLO_MODEL}


def run_webcam(weights, camera: int = 0, conf: float = 0.25, record=None, window: str = "YOLO real-time"):
    rec = YoloRecognizer(weights, conf=conf)
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Kamera {camera} tidak bisa dibuka")
    writer = None
    fps = 0.0
    prev = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for d in rec.detect(frame):
            frame = draw_box(frame, d.box, f"{d.label} {d.conf:.2f}")
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)  # FPS dihaluskan
        prev = now
        cv2.putText(frame, f"FPS {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        if record:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(record), cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
            writer.write(frame)
        cv2.imshow(window, frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=WEIGHTS, default="rps")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--record", default=None, help="simpan video ke path .mp4")
    args = ap.parse_args()
    run_webcam(WEIGHTS[args.task], args.camera, args.conf, args.record)
