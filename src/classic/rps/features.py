import cv2
import numpy as np
from skimage.feature import hog

from .segmentation import skin_mask_raw

WIN = 64
CELL = 8
BLOCK = 2
ORIENT = 9

CELLS_PER_WIN = WIN // CELL
BLOCKS_PER_WIN = CELLS_PER_WIN - BLOCK + 1
HOG_DIM = BLOCKS_PER_WIN * BLOCKS_PER_WIN * BLOCK * BLOCK * ORIENT
SKIN_DIM = CELLS_PER_WIN * CELLS_PER_WIN


def hog_blocks(gray: np.ndarray) -> np.ndarray:
    # (n_blok_y, n_blok_x, 36)
    blocks = hog(
        gray,
        orientations=ORIENT,
        pixels_per_cell=(CELL, CELL),
        cells_per_block=(BLOCK, BLOCK),
        block_norm="L2-Hys",
        feature_vector=False,
    )
    return blocks.reshape(blocks.shape[0], blocks.shape[1], -1)


def skin_cells(bgr: np.ndarray) -> np.ndarray:
    # fraksi piksel kulit per sel, (n_sel_y, n_sel_x)
    mask = skin_mask_raw(bgr).astype(np.float32)
    ny, nx = mask.shape[0] // CELL, mask.shape[1] // CELL
    mask = mask[: ny * CELL, : nx * CELL]
    return mask.reshape(ny, CELL, nx, CELL).mean(axis=(1, 3))


def window_features(patch: np.ndarray) -> np.ndarray:
    # [HOG | kulit per sel], urutan harus sama dengan bobot HandDetector
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return np.concatenate([hog_blocks(gray).ravel(), skin_cells(patch).ravel()]).astype(
        np.float32
    )


def hog_image(patch: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    _, vis = hog(
        gray,
        orientations=ORIENT,
        pixels_per_cell=(CELL, CELL),
        cells_per_block=(BLOCK, BLOCK),
        block_norm="L2-Hys",
        visualize=True,
    )
    vis = vis / (vis.max() + 1e-9) * 255
    return vis.astype(np.uint8)


def square_box(box) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)


def crop_square(img: np.ndarray, box, size: int = WIN) -> np.ndarray:
    # bagian di luar citra diisi replikasi tepi
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    pad = max(0, -x1, -y1, x2 - w, y2 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x1, y1, x2, y2 = x1 + pad, y1 + pad, x2 + pad, y2 + pad
    crop = img[y1:y2, x1:x2]
    interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interp)


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
