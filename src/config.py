from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# Rock-paper-scissors
RPS_DIR = DATA_DIR / "rock-paper-scissors"
RPS_DATA_YAML = RPS_DIR / "data.yaml"
RPS_CLASSES = ["paper", "rock", "scissors"]  # urutan sesuai data.yaml

RPS_CLASSIC_MODEL = MODELS_DIR / "classic" / "rps_classic.joblib"
RPS_YOLO_MODEL = MODELS_DIR / "yolo" / "rps_best.pt"

# Playing cards
CARDS_DIR = DATA_DIR / "playing-cards"
CARDS_DATA_YAML = CARDS_DIR / "data.yaml"
CARDS_YOLO_MODEL = MODELS_DIR / "yolo" / "cards_occ_best.pt"  # versi pertama: cards_best.pt

CARDS_CLASSIC_MODEL = MODELS_DIR / "classic" / "cards_classic.joblib"
CARDS_CLASSES = sorted(
    f"{r}{s}"
    for r in ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
    for s in ["C", "D", "H", "S"]
)

CLASSIC_MAX_SIDE = 640  # sisi terpanjang citra sebelum diproses metode klasik
