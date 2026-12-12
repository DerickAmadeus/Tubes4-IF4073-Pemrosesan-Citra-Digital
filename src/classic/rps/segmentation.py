import cv2
import numpy as np

# Ambang kulit pada ruang YCrCb (Chai & Ngan, 1999)
CR_RANGE = (133, 173)
CB_RANGE = (77, 127)


def skin_mask_raw(bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, CR_RANGE[0], CB_RANGE[0]], dtype=np.uint8)
    upper = np.array([255, CR_RANGE[1], CB_RANGE[1]], dtype=np.uint8)
    return (cv2.inRange(ycrcb, lower, upper) > 0).astype(np.uint8)


def skin_mask(bgr: np.ndarray) -> np.ndarray:
    mask = skin_mask_raw(bgr) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask
