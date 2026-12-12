from dataclasses import dataclass, field

import cv2
import joblib
import numpy as np

from src import config

from .detector import HandDetector
from .features import candidate_features, crop_square, hog_image
from .segmentation import skin_mask

BG = 3  # indeks kelas latar pada re-ranker (0-2 = gestur)


@dataclass
class ClassicResult:
    class_id: int  # -1 jika tangan tidak ditemukan
    label: str
    confidence: float
    box: tuple[float, float, float, float] | None  # koordinat citra asli
    steps: dict[str, np.ndarray] = field(default_factory=dict)  # citra hasil antara


class RerankerEnsemble:
    """Rata-rata probabilitas beberapa re-ranker yang dilatih dengan seed sampling berbeda."""

    def __init__(self, models):
        self.models = models

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)


def preprocess(img: np.ndarray, max_side: int = config.CLASSIC_MAX_SIDE):
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return img, scale


class RPSClassicRecognizer:
    """Tahap 1: HandDetector (SVM linear) mengusulkan kandidat jendela.
    Tahap 2: re-ranker SVM RBF menilai kandidat ke {paper, rock, scissors, latar}.
    """

    def __init__(self, detector: HandDetector, reranker, classes=config.RPS_CLASSES,
                 top_k: int = 30, min_hand: float = 0.0, tta: bool = True):
        self.detector = detector
        self.reranker = reranker
        self.classes = list(classes)
        self.top_k = top_k
        self.min_hand = min_hand
        self.tta = tta  # rata-rata prediksi kandidat asli & cerminannya

    def save(self, path):
        joblib.dump(
            {
                "det_w_hog": self.detector.w_hog,
                "det_w_skin": self.detector.w_skin,
                "det_bias": self.detector.bias,
                "det_fracs": (self.detector.min_frac, self.detector.max_frac, self.detector.scale_step),
                "reranker": self.reranker,
                "classes": self.classes,
                "top_k": self.top_k,
                "min_hand": self.min_hand,
                "tta": self.tta,
            },
            path,
        )

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        weights = np.concatenate([d["det_w_hog"].ravel(), d["det_w_skin"].ravel()])
        det = HandDetector(weights, d["det_bias"], *d["det_fracs"])
        return cls(det, d["reranker"], d["classes"], d["top_k"], d["min_hand"], d.get("tta", False))

    def predict(self, img: np.ndarray, with_steps: bool = False) -> ClassicResult:
        small, scale = preprocess(img)
        cands = self.detector.detect(small, top_k=self.top_k, nms_iou=0.5)
        if not cands:
            return ClassicResult(-1, "tidak terdeteksi", 0.0, None)
        proba = self.reranker.predict_proba(np.array([candidate_features(small, c.box) for c in cands]))
        if self.tta:
            flipped = np.array([candidate_features(small, c.box, flip=True) for c in cands])
            proba = (proba + self.reranker.predict_proba(flipped)) / 2
        hand = 1 - proba[:, BG]
        best = int(hand.argmax())
        cls_id = int(proba[best, :BG].argmax())
        conf = float(proba[best, cls_id])
        box = tuple(float(v) / scale for v in cands[best].box)
        if hand[best] < self.min_hand:
            cls_id, conf = -1, 0.0

        res = ClassicResult(cls_id, self.classes[cls_id] if cls_id >= 0 else "tidak terdeteksi", conf, box)
        if with_steps:
            res.steps = self._steps(small, cands, hand, best)
        return res

    def _steps(self, small, cands, hand, best):
        vis = small.copy()
        for i in np.argsort(hand)[-5:]:
            x1, y1, x2, y2 = (int(round(v)) for v in cands[i].box)
            color = (0, 200, 0) if i == best else (0, 140, 255)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2 if i == best else 1)
            cv2.putText(vis, f"{hand[i]:.2f}", (x1 + 3, y1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        crop = crop_square(small, cands[best].box, 128)
        hog_vis = cv2.resize(hog_image(cv2.resize(crop, (64, 64))), (128, 128), interpolation=cv2.INTER_NEAREST)
        return {
            "Mask kulit (YCrCb)": skin_mask(small),
            "Kandidat jendela (skor tangan)": vis,
            "Crop tangan": crop,
            "Visualisasi HOG": hog_vis,
        }
