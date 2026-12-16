import cv2
import joblib
import numpy as np

from src import config
from src.classic.rps.recognizer import ClassicResult

from .card_detection import detect_card
from .features import corner_quality, extract_corner_features

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS = ["C", "D", "H", "S"]


def parse_card_label(label: str) -> tuple[str, str]:
    """Pisahkan label kartu (mis. '10C', 'AH') menjadi (rank, suit)."""
    return label[:-1], label[-1]


def fuse_corners(p_rank: np.ndarray, p_suit: np.ndarray, quality, fusion: str = "avg"):
    """Gabungkan probabilitas dua pojok (baris 0 = kiri-atas, 1 = kanan-bawah diputar 180°).

    avg     : rata-rata biasa
    prod    : perkalian (pojok yang ragu-ragu hampir tidak berpengaruh)
    maxconf : pakai pojok yang paling yakin
    quality : rata-rata berbobot kualitas pojok (fraksi piksel kertas)
    """
    if fusion == "prod":
        pr, ps = np.prod(p_rank + 1e-6, axis=0), np.prod(p_suit + 1e-6, axis=0)
        return pr / pr.sum(), ps / ps.sum()
    if fusion == "maxconf":
        i = int(np.argmax(p_rank.max(axis=1) * p_suit.max(axis=1)))
        return p_rank[i], p_suit[i]
    if fusion == "quality":
        w = np.asarray(quality, dtype=np.float64) ** 2 + 1e-3
        w = w / w.sum()
        return w @ p_rank, w @ p_suit
    return p_rank.mean(axis=0), p_suit.mean(axis=0)


class CardsClassicRecognizer:
    """Tahap 1: Deteksi kontur kartu & perspective warp (200x300).
    Tahap 2: Ekstraksi fitur HOG + biner (+ warna) pada pojok kartu.
    Tahap 3: Klasifikasi terpisah Rank (13 kelas) & Suit (4 kelas) -> 52 kelas kartu.
    """

    def __init__(
        self,
        rank_clf,
        suit_clf,
        classes=config.CARDS_CLASSES,
        ranks=RANKS,
        suits=SUITS,
        use_both_corners: bool = True,
        fusion: str = "avg",
        det_params: dict | None = None,
    ):
        self.rank_clf = rank_clf
        self.suit_clf = suit_clf
        self.classes = list(classes)
        self.ranks = list(ranks)
        self.suits = list(suits)
        self.use_both_corners = use_both_corners
        self.fusion = fusion  # cara menggabungkan dua pojok, lihat fuse_corners
        self.det_params = dict(det_params or {})  # argumen tambahan detect_card (refine, aspect_max, ...)
        self._label_to_id = {lbl: i for i, lbl in enumerate(self.classes)}

    def save(self, path):
        joblib.dump(
            {
                "rank_clf": self.rank_clf,
                "suit_clf": self.suit_clf,
                "classes": self.classes,
                "ranks": self.ranks,
                "suits": self.suits,
                "use_both_corners": self.use_both_corners,
                "fusion": self.fusion,
                "det_params": self.det_params,
            },
            path,
        )

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        return cls(
            d["rank_clf"],
            d["suit_clf"],
            d["classes"],
            d["ranks"],
            d["suits"],
            d.get("use_both_corners", True),
            d.get("fusion", "avg"),  # model lama: rata-rata biasa, deteksi default
            d.get("det_params"),
        )

    def predict(self, img: np.ndarray, with_steps: bool = False) -> ClassicResult:
        det = detect_card(img, **self.det_params)
        if det is None:
            return ClassicResult(-1, "tidak terdeteksi", 0.0, None)

        f_rank, f_suit, rank_bin, suit_bin = extract_corner_features(det.corner)
        if self.use_both_corners:
            f_rank2, f_suit2, rank_bin2, suit_bin2 = extract_corner_features(det.corner_alt)
            quality = [corner_quality(det.corner), corner_quality(det.corner_alt)]
            p_rank, p_suit = fuse_corners(self.rank_clf.predict_proba(np.stack([f_rank, f_rank2])),
                                          self.suit_clf.predict_proba(np.stack([f_suit, f_suit2])),
                                          quality, self.fusion)
            if quality[1] > quality[0]:  # visualisasi dari pojok yang lebih bersih
                rank_bin, suit_bin = rank_bin2, suit_bin2
        else:
            p_rank = self.rank_clf.predict_proba(f_rank[None, :])[0]
            p_suit = self.suit_clf.predict_proba(f_suit[None, :])[0]

        rank_idx = int(np.argmax(p_rank))
        suit_idx = int(np.argmax(p_suit))
        label = f"{self.ranks[rank_idx]}{self.suits[suit_idx]}"
        cls_id = self._label_to_id.get(label, -1)
        conf = float(p_rank[rank_idx] * p_suit[suit_idx])

        res = ClassicResult(cls_id, label if cls_id >= 0 else "tidak terdeteksi", conf, det.box)
        if with_steps:
            # Gabungkan visualisasi biner Rank dan Suit
            r_vis = cv2.resize(rank_bin, (64, 96), interpolation=cv2.INTER_NEAREST)
            s_vis = cv2.resize(suit_bin, (64, 64), interpolation=cv2.INTER_NEAREST)
            sep = np.full((8, 64), 128, dtype=np.uint8)
            rs_vis = np.vstack([r_vis, sep, s_vis])

            res.steps = {
                "Mask biner kartu": det.mask,
                "Deteksi kontur kartu": det.vis_contour,
                "Kartu hasil warp (200x300)": det.warped,
                "Segmentasi Rank & Suit": rs_vis,
            }
        return res