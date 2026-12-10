from dataclasses import dataclass

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .features import (
    BLOCKS_PER_WIN,
    CELL,
    CELLS_PER_WIN,
    HOG_DIM,
    WIN,
    hog_blocks,
    iou,
    skin_cells,
)


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    score: float


class HandDetector:
    """Sliding window HOG + kulit, dinilai SVM linear."""

    def __init__(
        self,
        weights: np.ndarray,
        bias: float,
        min_frac: float = 0.18,
        max_frac: float = 1.0,
        scale_step: float = 1.2,
    ):
        self.w_hog = weights[:HOG_DIM].reshape(BLOCKS_PER_WIN, BLOCKS_PER_WIN, -1)
        self.w_skin = weights[HOG_DIM:].reshape(CELLS_PER_WIN, CELLS_PER_WIN)
        self.bias = float(bias)
        self.min_frac = min_frac  # ukuran jendela relatif sisi terpendek citra
        self.max_frac = max_frac
        self.scale_step = scale_step

    def window_fracs(self) -> list[float]:
        fracs, f = [], self.min_frac
        while f <= self.max_frac + 1e-6:
            fracs.append(f)
            f *= self.scale_step
        return fracs

    def score_level(self, level: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(level, cv2.COLOR_BGR2GRAY)
        blocks = hog_blocks(gray)
        if blocks.shape[0] < BLOCKS_PER_WIN or blocks.shape[1] < BLOCKS_PER_WIN:
            return np.empty((0, 0), np.float32)
        cells = skin_cells(level)

        # SVM linear -> skor semua jendela = korelasi bobot dengan peta fitur
        view = sliding_window_view(blocks, (BLOCKS_PER_WIN, BLOCKS_PER_WIN), axis=(0, 1))
        s_hog = np.einsum("yxkij,ijk->yx", view, self.w_hog, optimize=True)
        view = sliding_window_view(cells, (CELLS_PER_WIN, CELLS_PER_WIN))
        s_skin = np.einsum("yxij,ij->yx", view, self.w_skin, optimize=True)
        n_y = min(s_hog.shape[0], s_skin.shape[0])
        n_x = min(s_hog.shape[1], s_skin.shape[1])
        return s_hog[:n_y, :n_x] + s_skin[:n_y, :n_x] + self.bias

    def all_windows(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = img.shape[:2]
        short = min(h, w)
        boxes, scores = [], []
        for frac in self.window_fracs():
            scale = WIN / (frac * short)
            lw, lh = int(round(w * scale)), int(round(h * scale))
            if lw < WIN or lh < WIN:
                continue
            level = cv2.resize(img, (lw, lh), interpolation=cv2.INTER_AREA)
            s = self.score_level(level)
            if s.size == 0:
                continue
            ys, xs = np.mgrid[0 : s.shape[0], 0 : s.shape[1]]
            x1 = xs.ravel() * CELL / scale
            y1 = ys.ravel() * CELL / scale
            side = WIN / scale
            boxes.append(np.stack([x1, y1, x1 + side, y1 + side], axis=1))
            scores.append(s.ravel())
        return np.concatenate(boxes), np.concatenate(scores)

    def detect(self, img: np.ndarray, top_k: int = 5, nms_iou: float = 0.3) -> list[Detection]:
        boxes, scores = self.all_windows(img)
        order = np.argsort(-scores)[:1000]
        keep: list[Detection] = []
        for i in order:
            box = tuple(boxes[i])
            if all(iou(box, d.box) < nms_iou for d in keep):
                keep.append(Detection(box, float(scores[i])))
                if len(keep) == top_k:
                    break
        return keep
