"""Dataset augmentasi kartu untuk YOLO: gambar tengah kartu ditutup atau ditukar.

Uji oklusi menunjukkan YOLO kartu mengenali kelas dari gambar tengah (figur/pip). Dataset hanya memakai
satu desain dek, sehingga gambar tengah selalu identik untuk tiap kelas dan menjadi jalan pintas.
Skrip ini membuat train set yang gambar tengahnya tidak bisa dipercaya, supaya model membaca indeks pojok:
  - asli  : citra tidak diubah
  - tutup : area tengah kartu diisi warna kertas kartu itu sendiri
  - tukar : area tengah diganti gambar tengah kartu kelas lain
Posisi kartu diambil dari detektor kontur metode klasik; citra yang kartunya tidak terdeteksi (atau
deteksinya meleset dari bounding box label) tetap asli. Label tidak berubah.
Valid set = valid asli + salinan "tutup" (dipakai Ultralytics memilih checkpoint). Test set tidak disentuh.

Contoh: uv run scripts/make_cards_occ.py
Lalu:   uv run scripts/train_yolo.py --task cards --data data/playing-cards-occ/data.yaml ...
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from ultralytics.utils import YAML

from src import config
from src.classic.cards.card_detection import detect_card
from src.classic.cards.features import paper_mask
from src.common.dataset import load_split, read_image, yolo_to_xyxy

OUT_DIR = config.DATA_DIR / "playing-cards-occ"
CW, CH = 400, 600  # kartu tegak beresolusi cukup untuk menyalin gambar tengah
RECT = np.float32([[0, 0], [CW - 1, 0], [CW - 1, CH - 1], [0, CH - 1]])
MODES = ("asli", "tutup", "tukar")


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def card_quad(img, sample, min_iou: float):
    """Sudut kartu (4, 2) dari detektor klasik, atau None jika gagal / meleset dari label."""
    det = detect_card(img, refine=True, min_rect=0.80, fb_rect=0.68, aspect_max=1.9)
    if det is None:
        return None
    h, w = img.shape[:2]
    if iou(det.box, yolo_to_xyxy(sample.bbox, w, h)) < min_iou:
        return None
    return det.quad.astype(np.float32)


def center_mask(shape, quad, rng) -> np.ndarray:
    """Mask area tengah kartu. Margin diacak supaya tepi tutupan tidak selalu di posisi yang sama;
    margin x >= 0,20 dan y >= 0,10 menjaga indeks pojok (x < 0,19, y < 0,32) tetap utuh."""
    mx, my = rng.uniform(0.20, 0.26), rng.uniform(0.10, 0.16)
    poly = np.float32([[mx * CW, my * CH], [(1 - mx) * CW, my * CH],
                       [(1 - mx) * CW, (1 - my) * CH], [mx * CW, (1 - my) * CH]])
    poly = cv2.perspectiveTransform(poly[None], cv2.getPerspectiveTransform(RECT, quad))[0]
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.round(poly)), 255)
    return mask


def upright(img, quad) -> np.ndarray:
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, RECT), (CW, CH))


def paper_color(card) -> np.ndarray:
    px = card[paper_mask(card) > 0]
    return np.median(px, axis=0) if len(px) > 100 else np.array([235.0, 235.0, 235.0])


def cover(img, quad, rng) -> np.ndarray:
    mask = center_mask(img.shape, quad, rng)
    fill = paper_color(upright(img, quad)) + rng.normal(0, 3, img.shape)  # sedikit derau agar tidak rata sempurna
    out = img.copy()
    out[mask > 0] = np.clip(fill, 0, 255).astype(np.uint8)[mask > 0]
    return out


def swap(img, quad, donor_img, donor_quad, rng) -> np.ndarray:
    donor = upright(donor_img, donor_quad).astype(np.float32)
    if rng.random() < 0.5:
        donor = cv2.rotate(donor, cv2.ROTATE_180)
    # samakan kecerahan kertas donor dengan kertas kartu sasaran
    gain = np.clip(paper_color(upright(img, quad)) / np.maximum(paper_color(donor.astype(np.uint8)), 1), 0.7, 1.3)
    donor = np.clip(donor * gain, 0, 255).astype(np.uint8)
    h, w = img.shape[:2]
    placed = cv2.warpPerspective(donor, cv2.getPerspectiveTransform(RECT, quad), (w, h))
    mask = center_mask(img.shape, quad, rng)
    out = img.copy()
    out[mask > 0] = placed[mask > 0]
    return out


def save(img, sample, split: str, stem: str) -> Path:
    img_path = OUT_DIR / split / "images" / f"{stem}.png"
    cv2.imwrite(str(img_path), img)
    shutil.copy(sample.image_path.parent.parent / "labels" / f"{sample.image_path.stem}.txt",
                OUT_DIR / split / "labels" / f"{stem}.txt")
    return img_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-iou", type=float, default=0.85, help="IoU minimum deteksi klasik vs label")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for split in ("train", "valid"):
        (OUT_DIR / split / "images").mkdir(parents=True)
        (OUT_DIR / split / "labels").mkdir(parents=True)

    train = load_split(config.CARDS_DIR, "train")
    quads = {}
    for i, s in enumerate(train):
        q = card_quad(read_image(s.image_path), s, args.min_iou)
        if q is not None:
            quads[i] = q
        if (i + 1) % 500 == 0:
            print(f"deteksi train {i + 1}/{len(train)}", flush=True)
    donors = np.array(sorted(quads))

    rows, train_list = [], []
    for i, s in enumerate(train):
        mode = MODES[rng.integers(3)] if i in quads else "asli"
        donor = ""
        if mode == "asli":
            train_list.append(s.image_path)
        else:
            img = read_image(s.image_path)
            if mode == "tutup":
                out = cover(img, quads[i], rng)
            else:
                cand = donors[[train[j].class_id != s.class_id for j in donors]]
                j = int(rng.choice(cand))
                donor = train[j].image_path.name
                out = swap(img, quads[i], read_image(train[j].image_path), quads[j], rng)
            train_list.append(save(out, s, "train", f"{s.image_path.stem}_{mode}"))
        rows.append(("train", s.image_path.name, config.CARDS_CLASSES[s.class_id], mode, donor))

    valid_list = []
    for i, s in enumerate(load_split(config.CARDS_DIR, "valid")):
        valid_list.append(s.image_path)
        img = read_image(s.image_path)
        q = card_quad(img, s, args.min_iou)
        if q is not None:
            valid_list.append(save(cover(img, q, rng), s, "valid", f"{s.image_path.stem}_tutup"))
            rows.append(("valid", s.image_path.name, config.CARDS_CLASSES[s.class_id], "tutup", ""))

    (OUT_DIR / "train.txt").write_text("\n".join(p.resolve().as_posix() for p in train_list) + "\n")
    (OUT_DIR / "valid.txt").write_text("\n".join(p.resolve().as_posix() for p in valid_list) + "\n")
    names = YAML.load(config.CARDS_DATA_YAML)["names"]
    YAML.save(OUT_DIR / "data.yaml", {
        "train": (OUT_DIR / "train.txt").resolve().as_posix(),
        "val": (OUT_DIR / "valid.txt").resolve().as_posix(),
        "test": (config.CARDS_DIR / "test" / "images").resolve().as_posix(),
        "nc": len(names),
        "names": names,
    })
    with open(OUT_DIR / "manifest.csv", "w", newline="") as f:
        csv.writer(f).writerows([("split", "image", "class", "mode", "donor"), *rows])

    n = {m: sum(r[0] == "train" and r[3] == m for r in rows) for m in MODES}
    print(f"train: {len(train_list)} citra ({n}); kartu tidak terdeteksi/meleset: {len(train) - len(quads)}")
    n_cov = sum(r[0] == "valid" for r in rows)
    print(f"valid: {len(valid_list)} citra ({len(valid_list) - n_cov} asli + {n_cov} salinan tutup)")
    print(f"data.yaml: {OUT_DIR / 'data.yaml'}")


if __name__ == "__main__":
    main()
