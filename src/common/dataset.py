from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class Sample:
    image_path: Path
    class_id: int
    bbox: tuple[float, float, float, float]  # YOLO: xc, yc, w, h (ter-normalisasi)


def read_image(path) -> np.ndarray:
    # imdecode supaya path non-ASCII di Windows tetap terbaca
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Gagal membaca citra: {path}")
    return img


def load_split(dataset_dir: Path, split: str) -> list[Sample]:
    img_dir = Path(dataset_dir) / split / "images"
    lbl_dir = Path(dataset_dir) / split / "labels"
    samples = []
    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lines = (lbl_dir / f"{img_path.stem}.txt").read_text().split("\n")
        parts = next(line.split() for line in lines if line.strip())
        samples.append(
            Sample(
                image_path=img_path,
                class_id=int(parts[0]),
                bbox=tuple(float(v) for v in parts[1:5]),
            )
        )
    return samples


def yolo_to_xyxy(bbox, width: int, height: int) -> tuple[float, float, float, float]:
    xc, yc, w, h = bbox
    return (
        (xc - w / 2) * width,
        (yc - h / 2) * height,
        (xc + w / 2) * width,
        (yc + h / 2) * height,
    )
