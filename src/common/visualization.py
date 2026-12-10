import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw_box(img: np.ndarray, box, text: str, color=(0, 170, 0), label_below: bool = False) -> np.ndarray:
    out = img.copy()
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    thick = max(2, round(max(out.shape[:2]) / 300))
    cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
    scale = max(0.5, max(out.shape[:2]) / 900)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    if label_below:
        ty = min(y2 + th + base + 4, out.shape[0])
    else:
        ty = max(y1, th + base + 4)
    cv2.rectangle(out, (x1, ty - th - base - 4), (x1 + tw + 6, ty), color, -1)
    cv2.putText(out, text, (x1 + 3, ty - base - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick)
    return out


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, path, no_pred_col=True):
    cols = class_names + (["(tidak\nterdeteksi)"] if no_pred_col else [])
    size = max(4.5, 0.28 * len(cols) + 2)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks(range(len(cols)), cols, rotation=90 if len(cols) > 10 else 0)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Ground truth")
    ax.set_title(title)
    if len(cols) <= 12:
        thresh = cm.max() / 2 if cm.max() else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
