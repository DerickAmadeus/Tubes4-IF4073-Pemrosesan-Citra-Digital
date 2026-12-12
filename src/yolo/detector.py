from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO


@dataclass
class YoloDetection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    class_id: int
    label: str
    conf: float


class YoloRecognizer:
    def __init__(self, weights, conf: float = 0.25, iou: float = 0.7, imgsz: int = 640, device=None):
        self.model = YOLO(str(weights))
        self.names = self.model.names
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device

    def warmup(self):
        self.detect(np.zeros((self.imgsz, self.imgsz, 3), np.uint8))

    def detect(self, img_bgr: np.ndarray, conf: float | None = None) -> list[YoloDetection]:
        r = self.model.predict(
            img_bgr,
            conf=self.conf if conf is None else conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        dets = [
            YoloDetection(tuple(b.tolist()), int(c), self.names[int(c)], float(p))
            for b, c, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())
        ]
        return sorted(dets, key=lambda d: -d.conf)
