"""Komponen tampilan: citra + overlay bbox, kartu hasil per metode, dan tahapan metode klasik."""

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog, QFrame, QHBoxLayout, QLabel, QProgressBar, QSizePolicy, QVBoxLayout, QWidget,
)

from . import style
from .predictor import METHOD_DESC, METHODS, Prediction, display_label, short_label, visible_detections


def to_qimage(arr: np.ndarray) -> QImage:
    """numpy BGR / grayscale (uint8, bool, mask 0/1, atau float) -> QImage."""
    if arr.ndim == 2:
        a = arr
        if a.dtype == bool:
            a = a.astype(np.uint8) * 255
        elif a.dtype != np.uint8:
            a = a.astype(np.float32)
            a = (a - a.min()) / max(float(np.ptp(a)), 1e-9) * 255
        elif a.max() <= 1:
            a = a * 255
        a = np.ascontiguousarray(a, dtype=np.uint8)
        h, w = a.shape
        return QImage(a.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
    a = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
    h, w = a.shape[:2]
    return QImage(a.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()


def qimage_to_bgr(img: QImage) -> np.ndarray:
    img = img.convertToFormat(QImage.Format.Format_BGR888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    buf = np.frombuffer(img.constBits(), np.uint8)[: bpl * h]
    return buf.reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).copy()


def paint_detections(p: QPainter, dets, map_box, bounds: QRectF, task: str, color: str,
                     font_px: int, line_w: float):
    font = QFont(p.font())
    font.setPixelSize(font_px)
    font.setBold(True)
    p.setFont(font)
    fm = QFontMetricsF(font)
    for i in reversed(range(len(dets))):  # deteksi teratas digambar paling akhir (di atas)
        d = dets[i]
        if d.box is None:
            continue
        r = map_box(d.box)
        c = QColor(color)
        if i > 0:
            c.setAlpha(150)
        p.setPen(QPen(c, line_w if i == 0 else max(1.0, line_w * 0.6)))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(r, 3, 3)

        text = f"{short_label(task, d.label)}  {d.conf:.0%}"
        tw = fm.horizontalAdvance(text) + font_px * 0.9
        th = fm.height() + font_px * 0.35
        x = min(max(r.left(), bounds.left()), bounds.right() - tw)
        y = r.top() - th if r.top() - th >= bounds.top() else r.top()
        tag = QRectF(x, y, tw, th)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        p.drawRoundedRect(tag, 3, 3)
        p.setPen(QColor("#0b0e14"))
        p.drawText(tag, Qt.AlignmentFlag.AlignCenter, text)


def render_annotated(img_bgr: np.ndarray, dets, task: str, color: str) -> QImage:
    """Citra resolusi asli + bbox, untuk disimpan ke berkas."""
    q = to_qimage(img_bgr).convertToFormat(QImage.Format.Format_RGB32)
    h, w = img_bgr.shape[:2]
    side = max(w, h)
    p = QPainter(q)
    p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
    paint_detections(p, dets, lambda b: QRectF(b[0], b[1], b[2] - b[0], b[3] - b[1]), QRectF(0, 0, w, h),
                     task, color, max(12, round(side / 45)), max(2.0, side / 320))
    p.end()
    return q


class ImageView(QWidget):
    """Menampilkan citra (fit, rasio dijaga) dengan overlay bbox yang tetap tajam di ukuran layar mana pun."""

    clicked = Signal()

    def __init__(self, placeholder: str = "", parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(120, 90)
        self.placeholder = placeholder
        self._clickable = False
        self._img: QImage | None = None
        self._size = (1, 1)
        self._mirror = False
        self._dets = []
        self._task = "rps"
        self._color = style.ACCENT
        self._cache: QPixmap | None = None

    def set_clickable(self, on: bool):
        self._clickable = on
        self._update_cursor()

    def _update_cursor(self):
        on = self._clickable and self._img is None
        self.setCursor(Qt.CursorShape.PointingHandCursor if on else Qt.CursorShape.ArrowCursor)

    def set_image(self, arr: np.ndarray | None, mirror: bool = False):
        if arr is None:
            self._img = None
        else:
            if mirror:
                arr = arr[:, ::-1]
            self._img = to_qimage(arr)
            self._size = (arr.shape[1], arr.shape[0])
        self._mirror = mirror
        self._cache = None
        self._update_cursor()
        self.update()

    def set_detections(self, dets, task: str, color: str):
        self._dets = list(dets)
        self._task = task
        self._color = color
        self.update()

    def has_image(self) -> bool:
        return self._img is not None

    def _target(self) -> QRectF:
        w, h = self._size
        s = min(self.width() / w, self.height() / h)
        return QRectF((self.width() - w * s) / 2, (self.height() - h * s) / 2, w * s, h * s)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
                         | QPainter.RenderHint.TextAntialiasing)
        frame = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        if self._img is None:
            p.setPen(QPen(QColor(style.BORDER), 1.5, Qt.PenStyle.DashLine))
            p.setBrush(QColor(style.BG))
            p.drawRoundedRect(frame, 10, 10)
            p.setPen(QColor(style.MUTED))
            p.drawText(frame, Qt.AlignmentFlag.AlignCenter, self.placeholder)
            return

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(style.BG))
        p.drawRoundedRect(frame, 10, 10)
        t = self._target()
        dpr = self.devicePixelRatioF()
        want = QSize(max(1, round(t.width() * dpr)), max(1, round(t.height() * dpr)))
        if self._cache is None or self._cache.size() != want:
            # citra kecil (mask, HOG) diperbesar tanpa smoothing supaya pikselnya tetap jelas
            mode = (Qt.TransformationMode.FastTransformation if want.width() > 2 * self._img.width()
                    else Qt.TransformationMode.SmoothTransformation)
            self._cache = QPixmap.fromImage(self._img.scaled(want, Qt.AspectRatioMode.IgnoreAspectRatio, mode))
            self._cache.setDevicePixelRatio(dpr)
        p.drawPixmap(t.topLeft(), self._cache)

        if self._dets:
            w = self._size[0]
            s = t.width() / w

            def map_box(b):
                x1, y1, x2, y2 = b
                if self._mirror:
                    x1, x2 = w - x2, w - x1
                return QRectF(t.left() + x1 * s, t.top() + y1 * s, (x2 - x1) * s, (y2 - y1) * s)

            paint_detections(p, self._dets, map_box, t, self._task, self._color, 13, 2.5)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()


class ImageDialog(QDialog):
    def __init__(self, title: str, arr: np.ndarray, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(760, 560)
        lay = QVBoxLayout(self)
        view = ImageView()
        view.set_image(arr)
        lay.addWidget(view)


def _fixed_line(label: QLabel) -> QLabel:
    # tinggi tetap satu baris supaya tata letak tidak "loncat" saat teks kosong/berisi
    label.setMinimumHeight(label.fontMetrics().height() + 2)
    return label


class ResultPanel(QFrame):
    """Kartu hasil satu metode: citra + bbox, label prediksi, confidence, waktu inferensi."""

    def __init__(self, method: str, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.method = method
        self.task = "rps"
        self.color = style.METHOD_COLORS[method]

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(8)
        dot = QLabel("●")
        dot.setStyleSheet(f"color: {self.color}; font-size: 13pt;")
        name = QLabel(f"Metode {METHODS[method]}")
        name.setObjectName("panelTitle")
        self.desc = QLabel()
        self.desc.setObjectName("hint")
        self.desc.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.time_badge = QLabel()
        self.time_badge.setObjectName("badge")
        self.time_badge.setToolTip("Waktu inferensi per citra")
        head.addWidget(dot)
        head.addWidget(name)
        head.addWidget(self.desc, 1)
        head.addWidget(self.time_badge)
        lay.addLayout(head)

        self.view = ImageView()
        lay.addWidget(self.view, 1)

        foot = QHBoxLayout()
        foot.setSpacing(12)
        info = QVBoxLayout()
        info.setSpacing(0)
        self.title = QLabel()
        self.caption = _fixed_line(QLabel())
        self.caption.setObjectName("muted")
        info.addWidget(self.title)
        info.addWidget(self.caption)
        foot.addLayout(info, 1)

        meter = QVBoxLayout()
        meter.setSpacing(4)
        right = Qt.AlignmentFlag.AlignRight
        self.gt_label = _fixed_line(QLabel())
        self.conf_label = _fixed_line(QLabel())
        self.conf_label.setObjectName("muted")
        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setTextVisible(False)
        self.conf_bar.setFixedSize(170, 8)
        self.conf_bar.setStyleSheet(f"QProgressBar::chunk {{ background: {self.color}; border-radius: 4px; }}")
        meter.addStretch(1)
        meter.addWidget(self.gt_label, 0, right)
        meter.addWidget(self.conf_label, 0, right)
        meter.addWidget(self.conf_bar, 0, right)
        foot.addLayout(meter)
        lay.addLayout(foot)

        self.others = _fixed_line(QLabel())
        self.others.setObjectName("hint")
        lay.addWidget(self.others)

        self.set_task("rps")
        self.clear_result()

    def set_task(self, task: str):
        self.task = task
        self.desc.setText(METHOD_DESC[(task, self.method)])

    def show_image(self, img, mirror: bool = False):
        self.view.set_image(img, mirror)

    def set_placeholder(self, text: str, clickable: bool = False):
        self.view.placeholder = text
        self.view.set_clickable(clickable)
        self.view.update()

    def _set_title(self, text: str, color: str = style.TEXT, size: int = 20):
        self.title.setText(text)
        self.title.setStyleSheet(f"color: {color}; font-size: {size}pt; font-weight: 700;")

    def _reset(self, title: str, color: str, size: int, caption: str = ""):
        self.view.set_detections([], self.task, self.color)
        self._set_title(title, color, size)
        self.caption.setText(caption)
        self.gt_label.setText("")
        self.conf_label.setText("")
        self.conf_bar.setValue(0)
        self.others.setText("")
        self.time_badge.hide()

    def clear_result(self):
        self._reset("—", style.MUTED, 16)

    def set_busy(self, text: str):
        self._reset(text, style.MUTED, 13)

    def set_error(self, msg: str):
        self._reset("Gagal memproses", style.BAD, 13, msg)
        self.caption.setToolTip(msg)

    def set_prediction(self, pred: Prediction, min_conf: float, gt: str | None = None):
        dets = visible_detections(pred, min_conf)
        self.view.set_detections(dets, pred.task, self.color)
        self.time_badge.setText(f"⏱ {pred.ms:.0f} ms")
        self.time_badge.show()

        top = dets[0] if dets else None
        if top is None:
            self._set_title("Tidak terdeteksi", style.MUTED, 15)
            self.caption.setText(f"Tidak ada objek dengan confidence ≥ {min_conf:.0%}" if self.method == "yolo"
                                 else "Objek tidak ditemukan pada citra")
            self.conf_label.setText("")
            self.conf_bar.setValue(0)
        else:
            big, caption, red = display_label(pred.task, top.label)
            self._set_title(big, style.RED_SUIT if red else style.TEXT, 20)
            self.caption.setText(caption)
            self.conf_label.setText(f"Confidence {top.conf:.0%}")
            self.conf_bar.setValue(round(top.conf * 100))

        if gt is None:
            self.gt_label.setText("")
        elif top is not None and top.label == gt:
            self.gt_label.setText(f"<span style='color:{style.GOOD}'>✓ Sesuai label asli</span>")
        else:
            self.gt_label.setText(f"<span style='color:{style.BAD}'>✗ Label asli: {short_label(pred.task, gt)}</span>")

        rest = dets[1:6]
        self.others.setText(
            "Deteksi lain: " + "  ·  ".join(f"{short_label(pred.task, d.label)} {d.conf:.0%}" for d in rest)
            if rest else ""
        )


class _StepTile(QWidget):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.title = title
        self.arr = None
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        lbl = QLabel(title)
        lbl.setObjectName("hint")
        lbl.setToolTip(title)
        lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)  # judul panjang tidak melebarkan tile
        self.view = ImageView()
        self.view.setToolTip("Klik untuk memperbesar")
        self.view.setCursor(Qt.CursorShape.PointingHandCursor)
        self.view.clicked.connect(self._open)
        v.addWidget(lbl)
        v.addWidget(self.view, 1)

    def set_image(self, arr):
        self.arr = arr
        self.view.set_image(arr)
        self.view.setCursor(Qt.CursorShape.PointingHandCursor)

    def _open(self):
        if self.arr is not None:
            ImageDialog(self.title, self.arr, self.window()).exec()


class StepsStrip(QFrame):
    """Deretan citra hasil antara metode klasik (segmentasi, deteksi, fitur)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setMinimumHeight(130)
        v = QVBoxLayout(self)
        v.setContentsMargins(14, 10, 14, 12)
        v.setSpacing(8)
        head = QHBoxLayout()
        title = QLabel("Tahapan metode klasik")
        title.setObjectName("panelTitle")
        hint = QLabel("klik gambar untuk memperbesar")
        hint.setObjectName("hint")
        head.addWidget(title)
        head.addSpacing(6)
        head.addWidget(hint)
        head.addStretch(1)
        v.addLayout(head)

        self.row = QHBoxLayout()
        self.row.setSpacing(12)
        v.addLayout(self.row, 1)
        self.empty = QLabel("Tahapan pemrosesan metode klasik akan tampil di sini.")
        self.empty.setObjectName("hint")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.row.addWidget(self.empty)
        self.tiles: dict[str, _StepTile] = {}

    def set_steps(self, steps: dict):
        if list(steps) != list(self.tiles):
            for tile in self.tiles.values():
                self.row.removeWidget(tile)
                tile.hide()
                tile.deleteLater()
            self.tiles = {}
            for key in steps:
                tile = _StepTile(key)
                self.row.addWidget(tile, 1)
                self.tiles[key] = tile
        for key, arr in steps.items():
            self.tiles[key].set_image(arr)
        self.empty.setVisible(not steps)
