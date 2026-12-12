import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

NO_PRED = -1  # kegagalan deteksi/pengenalan, selalu dihitung salah


def evaluate(y_true, y_pred, n_classes: int) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(n_classes))
    # baris = kelas asli, kolom = prediksi + 1 kolom terakhir untuk "tidak terdeteksi"
    cm = confusion_matrix(y_true, y_pred, labels=labels + [NO_PRED])[:n_classes]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "confusion_matrix": cm,
        "n_no_pred": int((y_pred == NO_PRED).sum()),
    }
