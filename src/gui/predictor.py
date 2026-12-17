"""Penghubung GUI ke model: memuat model dan menyeragamkan keluaran metode klasik & YOLO."""

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src import config

TASKS = {"rps": "Batu-Gunting-Kertas", "cards": "Kartu Remi"}
METHODS = {"classic": "Klasik", "yolo": "YOLO"}
METHOD_DESC = {
    ("rps", "classic"): "Kulit YCrCb · HOG · SVM",
    ("cards", "classic"): "Kontur · warp · HOG · SVM",
    ("rps", "yolo"): "Deteksi objek deep learning",
    ("cards", "yolo"): "Deteksi objek deep learning",
}
# YOLO dijalankan dengan ambang rendah; ambang yang ditampilkan diatur dari slider tanpa inferensi ulang
YOLO_MIN_CONF = 0.05

RPS_NAMES = {"paper": ("Kertas", "✋"), "rock": ("Batu", "✊"), "scissors": ("Gunting", "✌️")}
SUITS = {"C": ("♣", "Keriting", False), "D": ("♦", "Wajik", True), "H": ("♥", "Hati", True), "S": ("♠", "Sekop", False)}
RANK_NAMES = {"A": "As", "J": "Jack", "Q": "Queen", "K": "King"}


def class_names(task: str) -> list[str]:
    return config.RPS_CLASSES if task == "rps" else config.CARDS_CLASSES


@dataclass
class Detection:
    box: tuple[float, float, float, float] | None  # x1, y1, x2, y2 pada citra asli
    class_id: int
    label: str  # nama kelas dataset, mis. "paper" atau "10C"
    conf: float


@dataclass
class Prediction:
    task: str
    method: str
    detections: list[Detection]  # urut confidence menurun; kosong = tidak terdeteksi
    ms: float
    steps: dict[str, np.ndarray] = field(default_factory=dict)  # citra tahapan (metode klasik)


def visible_detections(pred: Prediction, min_conf: float) -> list[Detection]:
    if pred.method == "classic":
        return pred.detections
    return [d for d in pred.detections if d.conf >= min_conf]


def load_model(task: str, method: str):
    if method == "classic":
        if task == "rps":
            from src.classic.rps.recognizer import RPSClassicRecognizer

            rec = RPSClassicRecognizer.load(config.RPS_CLASSIC_MODEL)
        else:
            from src.classic.cards.recognizer import CardsClassicRecognizer

            rec = CardsClassicRecognizer.load(config.CARDS_CLASSIC_MODEL)
        rec.predict(np.full((480, 640, 3), 128, np.uint8))  # warmup: inferensi pertama jauh lebih lambat
        return rec

    from src.yolo.detector import YoloRecognizer

    weights = config.RPS_YOLO_MODEL if task == "rps" else config.CARDS_YOLO_MODEL
    rec = YoloRecognizer(weights, conf=YOLO_MIN_CONF)
    rec.warmup()
    return rec


def device_info(method: str) -> str:
    if method == "classic":
        return "CPU"
    import torch

    return f"GPU ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"


def run_model(model, task: str, method: str, img: np.ndarray) -> Prediction:
    names = class_names(task)
    t0 = time.perf_counter()
    if method == "classic":
        r = model.predict(img, with_steps=True)
        dets = [Detection(r.box, r.class_id, names[r.class_id], r.confidence)] if r.class_id >= 0 else []
        steps = r.steps
    else:
        dets = [Detection(d.box, d.class_id, names[d.class_id], d.conf) for d in model.detect(img)]
        steps = {}
    return Prediction(task, method, dets, (time.perf_counter() - t0) * 1000, steps)


def short_label(task: str, label: str) -> str:
    """Label ringkas untuk overlay, mis. 'Kertas' atau '10♣'."""
    if task == "rps":
        return RPS_NAMES.get(label, (label,))[0]
    rank, suit = label[:-1], label[-1:]
    return f"{rank}{SUITS[suit][0]}" if suit in SUITS else label


def display_label(task: str, label: str) -> tuple[str, str, bool]:
    """(judul besar, keterangan, warna merah?) untuk kartu hasil."""
    if task == "rps":
        name, emoji = RPS_NAMES.get(label, (label, ""))
        return f"{emoji}  {name}", f"kelas: {label}", False
    rank, suit = label[:-1], label[-1:]
    if suit not in SUITS:
        return label, "", False
    sym, name, red = SUITS[suit]
    return f"{rank}{sym}", f"{RANK_NAMES.get(rank, rank)} {name} · kelas: {label}", red


def guess_task(path) -> str | None:
    """Tebak permasalahan dari folder foto (dataset, test_images, atau results)."""
    parts = [p.lower() for p in Path(path).parts]
    if "rock-paper-scissors" in parts or "rps" in parts:
        return "rps"
    if "playing-cards" in parts or "cards" in parts:
        return "cards"
    return None


def ground_truth(path, task: str) -> str | None:
    """Label asli jika diketahui: dari berkas label YOLO dataset, atau prefiks nama berkas (mis. 10C_valid_00001)."""
    path = Path(path)
    names = class_names(task)
    lbl = path.parent.parent / "labels" / f"{path.stem}.txt"
    if path.parent.name == "images" and lbl.is_file() and guess_task(path) == task:
        for line in lbl.read_text().splitlines():
            parts = line.split()
            if parts and parts[0].isdigit() and int(parts[0]) < len(names):
                return names[int(parts[0])]
        return None
    prefix = path.stem.split("_")[0].lower()
    return next((n for n in names if n.lower() == prefix), None)
