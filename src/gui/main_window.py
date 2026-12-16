"""Jendela utama GUI.

Pilih permasalahan (batu-gunting-kertas / kartu remi) dan metode (klasik, YOLO, atau bandingkan
keduanya), lalu beri input foto (buka berkas/folder, seret & lepas, tempel) atau kamera langsung.
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSlider, QSplitter, QStackedWidget, QVBoxLayout,
    QWidget,
)

from src import config
from src.common.dataset import read_image

from . import style
from .image_panel import ResultPanel, StepsStrip, qimage_to_bgr, render_annotated
from .predictor import METHODS, TASKS, ground_truth, guess_task, short_label, visible_detections
from .workers import CameraScanThread, CameraThread, MethodRunner, is_virtual

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MODES = {"classic": "Klasik", "yolo": "YOLO", "compare": "Bandingkan"}
PHOTO_HINT = "Seret & lepas foto ke sini\natau klik untuk memilih foto"


def list_images(folder) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def section(text: str) -> QLabel:
    lbl = QLabel(text.upper())
    lbl.setObjectName("section")
    return lbl


def hint(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("hint")
    lbl.setWordWrap(True)
    return lbl


def restyle(w: QWidget):
    w.style().unpolish(w)
    w.style().polish(w)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pengenalan Objek — Tubes 4 IF4073")
        self.setAcceptDrops(True)
        self.setMinimumSize(1000, 640)

        self.task = "rps"
        self.mode = "compare"
        self.source = "photo"
        self._job = 0
        self._min_job = 0  # hasil dengan job < ini sudah basi (task/sumber berganti)

        # state foto
        self.photo = None
        self.photo_name = ""
        self.photo_path: Path | None = None
        self.gt: str | None = None
        self.files: list[Path] = []
        self.file_idx = -1
        self.preds = {}  # method -> Prediction untuk foto saat ini
        self.photo_jobs = {}  # method -> job id untuk foto saat ini

        # state kamera
        self.camera: CameraThread | None = None
        self.cameras: list[tuple[int, str]] | None = None  # None = belum dipindai
        self._cam_name: str | None = None  # nama kamera pilihan terakhir (dipertahankan saat pindai ulang)
        self._scan: CameraScanThread | None = None
        self._start_after_scan = False
        self._filling_combo = False
        self.frame = None
        self.live_preds = {}
        self._seen = -1
        self._last_t = 0.0
        self._last_top = 0.0
        self.cam_fps = 0.0
        self.cam_timer = QTimer(self)
        self.cam_timer.setInterval(15)
        self.cam_timer.timeout.connect(self._on_tick)

        self.devices = {}
        self.runners = {}
        for m in METHODS:
            r = MethodRunner(m, self)
            r.result.connect(self._on_result)
            r.error.connect(self._on_error)
            r.loading.connect(self._on_loading)
            r.loaded.connect(self._on_loaded)
            self.runners[m] = r

        self._build_ui()
        self._build_shortcuts()
        self._apply_mode()
        self._restore_photo()
        self._update_topbar()
        QTimer.singleShot(0, self._preload)
        if sys.platform == "win32" or sys.platform.startswith("linux"):
            # nama kamera dibaca dari sistem tanpa membuka kamera, jadi aman dipindai sejak awal
            QTimer.singleShot(0, lambda: self._scan_cameras(start_after=False))

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        root = QWidget()
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        h.addWidget(self._build_sidebar())
        h.addWidget(self._build_content(), 1)
        self.setCentralWidget(root)
        self.device_label = QLabel("Memuat model…")
        self.device_label.setContentsMargins(0, 0, 10, 0)
        self.statusBar().addPermanentWidget(self.device_label)
        self.statusBar().setSizeGripEnabled(False)

    def _group(self, layout, options: dict, current: str, on_click, prop: str, vertical=False):
        box = QVBoxLayout() if vertical else QHBoxLayout()
        box.setSpacing(6)
        group = QButtonGroup(self)
        keys = list(options)
        btns = {}
        for i, (key, text) in enumerate(options.items()):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setProperty(prop, True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setChecked(key == current)
            group.addButton(b, i)
            box.addWidget(b)
            btns[key] = b
        group.idClicked.connect(lambda i: on_click(keys[i]))
        layout.addLayout(box)
        return btns

    def _build_sidebar(self):
        side = QFrame()
        side.setObjectName("sidebar")
        v = QVBoxLayout(side)
        v.setContentsMargins(18, 20, 18, 16)
        v.setSpacing(8)

        title = QLabel("Pengenalan Objek")
        title.setObjectName("brandTitle")
        sub = QLabel("IF4073 Pemrosesan Citra Digital · Tubes 4")
        sub.setObjectName("brandSub")
        sub.setWordWrap(True)
        v.addWidget(title)
        v.addWidget(sub)

        v.addWidget(section("Permasalahan"))
        self.task_btns = self._group(v, {"rps": "✊   Batu · Gunting · Kertas", "cards": "🃏   Kartu Remi"},
                                     self.task, self._set_task, "task", vertical=True)

        v.addWidget(section("Metode"))
        self.mode_btns = self._group(v, MODES, self.mode, self._set_mode, "seg")
        self.mode_btns["compare"].setToolTip("Jalankan metode klasik dan YOLO berdampingan")

        v.addWidget(section("Sumber input"))
        self.source_btns = self._group(v, {"photo": "🖼  Foto", "camera": "🎥  Kamera"}, self.source,
                                       self._set_source, "seg")
        self.source_stack = QStackedWidget()
        self.source_stack.addWidget(self._build_photo_page())
        self.source_stack.addWidget(self._build_camera_page())
        v.addWidget(self.source_stack)

        v.addWidget(section("Ambang confidence YOLO"))
        row = QHBoxLayout()
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(5, 95)
        self.conf_slider.setValue(25)
        self.conf_slider.valueChanged.connect(self._on_conf)
        self.conf_value = QLabel("25%")
        self.conf_value.setFixedWidth(40)
        self.conf_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.conf_slider, 1)
        row.addWidget(self.conf_value)
        v.addLayout(row)
        v.addWidget(hint("Deteksi YOLO di bawah ambang ini disembunyikan."))

        v.addStretch(1)
        self.save_btn = QPushButton("💾   Simpan hasil")
        self.save_btn.setToolTip("Simpan citra beranotasi (Ctrl+S)")
        self.save_btn.clicked.connect(self._save)
        v.addWidget(self.save_btn)

        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedWidth(300)
        return scroll

    def _build_photo_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 4, 0, 0)
        v.setSpacing(6)
        open_btn = QPushButton("Buka foto…")
        open_btn.setObjectName("primary")
        open_btn.setToolTip("Ctrl+O")
        open_btn.clicked.connect(self._open_photo)
        folder_btn = QPushButton("Buka folder…")
        folder_btn.setToolTip("Ctrl+Shift+O")
        folder_btn.clicked.connect(self._open_folder)
        v.addWidget(open_btn)
        v.addWidget(folder_btn)
        v.addWidget(hint("Bisa juga seret & lepas foto/folder ke jendela, atau tempel gambar (Ctrl+V). "
                         "Pindah foto dalam folder dengan tombol ← →."))
        return w

    def _build_camera_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 4, 0, 0)
        v.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.cam_combo = QComboBox()
        self.cam_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cam_combo.setMinimumContentsLength(8)
        self.cam_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.cam_combo.setToolTip("Pilih kamera — bisa diganti saat kamera menyala (tombol C)")
        self.cam_combo.addItem("Belum dipindai")
        self.cam_combo.currentIndexChanged.connect(self._on_cam_changed)
        self.cam_refresh = QPushButton("⟳")
        self.cam_refresh.setObjectName("nav")
        self.cam_refresh.setToolTip("Cari ulang kamera (mis. setelah mencolok webcam USB)")
        self.cam_refresh.clicked.connect(self._refresh_cameras)
        row.addWidget(self.cam_combo, 1)
        row.addWidget(self.cam_refresh)
        v.addLayout(row)
        self.mirror_chk = QCheckBox("Tampilan cermin")
        self.mirror_chk.setChecked(True)
        self.mirror_chk.setToolTip("Hanya membalik tampilan; model tetap menerima citra asli.")
        v.addWidget(self.mirror_chk)
        self.cam_btn = QPushButton()
        self.cam_btn.clicked.connect(self._toggle_camera)
        v.addWidget(self.cam_btn)
        self.snap_btn = QPushButton("📸   Ambil foto")
        self.snap_btn.setToolTip("Spasi")
        self.snap_btn.clicked.connect(self._snapshot)
        v.addWidget(self.snap_btn)
        v.addWidget(hint("Ambil foto membekukan frame kamera lalu menganalisisnya seperti foto biasa "
                         "(termasuk tahapan metode klasik)."))
        self._set_cam_button(False)
        return w

    def _build_content(self):
        content = QWidget()
        v = QVBoxLayout(content)
        v.setContentsMargins(18, 14, 18, 10)
        v.setSpacing(12)

        top = QHBoxLayout()
        top.setSpacing(8)
        info = QVBoxLayout()
        info.setSpacing(0)
        self.top_title = QLabel()
        self.top_title.setObjectName("topTitle")
        self.top_sub = QLabel()
        self.top_sub.setObjectName("muted")
        for lbl in (self.top_title, self.top_sub):
            lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            info.addWidget(lbl)
        top.addLayout(info, 1)
        self.prev_btn = QPushButton("◀")
        self.next_btn = QPushButton("▶")
        self.counter = QLabel()
        self.counter.setObjectName("muted")
        for b, d, tip in ((self.prev_btn, -1, "Foto sebelumnya (←)"), (self.next_btn, 1, "Foto berikutnya (→)")):
            b.setObjectName("nav")
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, d=d: self._step(d))
        top.addWidget(self.prev_btn)
        top.addWidget(self.counter)
        top.addWidget(self.next_btn)
        v.addLayout(top)

        panels = QWidget()
        ph = QHBoxLayout(panels)
        ph.setContentsMargins(0, 0, 0, 0)
        ph.setSpacing(12)
        self.panels: dict[str, ResultPanel] = {}
        for m in METHODS:
            p = ResultPanel(m)
            p.view.clicked.connect(self._on_view_clicked)
            ph.addWidget(p, 1)
            self.panels[m] = p
        self.steps = StepsStrip()

        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(panels)
        split.addWidget(self.steps)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(0, 1)
        split.setSizes([620, 210])
        split.setHandleWidth(10)
        v.addWidget(split, 1)
        return content

    def _build_shortcuts(self):
        for seq, fn in [
            ("Ctrl+O", self._open_photo),
            ("Ctrl+Shift+O", self._open_folder),
            ("Ctrl+V", self._paste),
            ("Ctrl+S", self._save),
            ("Left", lambda: self._step(-1)),
            ("Right", lambda: self._step(1)),
            ("Space", self._snapshot),
            ("C", self._next_camera),
        ]:
            QShortcut(QKeySequence(seq), self).activated.connect(fn)

    def _set_cam_button(self, running: bool):
        self.cam_btn.setText("■   Hentikan kamera" if running else "▶   Mulai kamera")
        self.cam_btn.setObjectName("danger" if running else "primary")
        restyle(self.cam_btn)
        self.snap_btn.setEnabled(running)

    # ------------------------------------------------------------------ helper
    def _active(self) -> list[str]:
        return list(METHODS) if self.mode == "compare" else [self.mode]

    def _new_job(self) -> int:
        self._job += 1
        return self._job

    def _min_conf(self, method: str) -> float:
        return self.conf_slider.value() / 100 if method == "yolo" else 0.0

    def _preload(self):
        for r in self.runners.values():
            r.preload(self.task)

    def _start_dir(self) -> str:
        sub = "rock-paper-scissors" if self.task == "rps" else "playing-cards"
        for d in (self.photo_path.parent if self.photo_path else None,
                  config.DATA_DIR / sub / "test" / "images", config.ROOT / "test_images", config.ROOT):
            if d is not None and d.is_dir():
                return str(d)
        return ""

    # ------------------------------------------------------------------ pilihan sidebar
    def _set_task(self, key: str, rerun: bool = True):
        if key == self.task:
            return
        self.task = key
        self.task_btns[key].setChecked(True)
        self._min_job = self._job + 1
        self.preds.clear()
        self.photo_jobs.clear()
        self.live_preds.clear()
        self.gt = ground_truth(self.photo_path, key) if self.photo_path else None
        for p in self.panels.values():
            p.set_task(key)
            p.clear_result()
        self.steps.set_steps({})
        self._preload()
        if rerun and self.source == "photo":
            self._restore_photo()
        self._update_topbar()

    def _set_mode(self, key: str):
        self.mode = key
        self.mode_btns[key].setChecked(True)
        self._apply_mode()
        if self.source == "photo":
            self._restore_photo()

    def _apply_mode(self):
        active = self._active()
        for m, p in self.panels.items():
            p.setVisible(m in active)
        self.steps.setVisible("classic" in active)

    def _set_source(self, key: str):
        if key == self.source:
            return
        self.source = key
        self.source_btns[key].setChecked(True)
        self.source_stack.setCurrentIndex(0 if key == "photo" else 1)
        self._min_job = self._job + 1
        if key == "camera":
            self._start_camera()
        else:
            self._stop_camera()
            self._restore_photo()
        self._update_topbar()

    def _on_conf(self, value: int):
        self.conf_value.setText(f"{value}%")
        pred = (self.preds if self.source == "photo" else self.live_preds).get("yolo")
        if pred is not None:
            self.panels["yolo"].set_prediction(pred, value / 100, self.gt if self.source == "photo" else None)

    # ------------------------------------------------------------------ foto
    def _restore_photo(self):
        """Tampilkan foto saat ini + hasil yang sudah ada; jalankan metode aktif yang belum punya hasil."""
        self.photo_jobs = {m: j for m, j in self.photo_jobs.items() if m in self.preds or j >= self._min_job}
        for m, p in self.panels.items():
            p.set_placeholder(PHOTO_HINT, clickable=True)
            p.show_image(self.photo)
            if m in self.preds:
                p.set_prediction(self.preds[m], self._min_conf(m), self.gt)
            elif m not in self.photo_jobs:
                p.clear_result()
        if self.photo is not None:
            for m in self._active():
                if m not in self.photo_jobs:
                    self._submit_photo(m)
        self.steps.set_steps(self.preds["classic"].steps if "classic" in self.preds else {})

    def _submit_photo(self, method: str):
        job = self._new_job()
        self.photo_jobs[method] = job
        r = self.runners[method]
        self.panels[method].set_busy("Memproses…" if self.task in r.ready else "Memuat model…")
        r.submit(job, self.task, self.photo)

    def _set_photo(self, img, name: str, path: Path | None = None):
        self.photo, self.photo_name, self.photo_path = img, name, path
        self.gt = ground_truth(path, self.task) if path else None
        self.preds.clear()
        self.photo_jobs.clear()
        if self.source != "photo":
            self._set_source("photo")  # menghentikan kamera lalu memanggil _restore_photo
        else:
            self._restore_photo()
        self._update_topbar()

    def _open_photo(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Pilih foto", self._start_dir(),
            "Citra (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff);;Semua berkas (*)")
        if path:
            self._open_path(Path(path))

    def _open_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Pilih folder foto", self._start_dir())
        if path:
            self._open_path(Path(path))

    def _open_path(self, path: Path):
        """Folder -> semua citra di dalamnya. Berkas -> citra itu, dan ← → menelusuri foto lain di foldernya."""
        if path.is_dir():
            files, idx = list_images(path), 0
            if not files:
                QMessageBox.information(self, "Tidak ada foto", f"Tidak ada berkas citra di folder:\n{path}")
                return
        else:
            files = list_images(path.parent)
            idx = files.index(path) if path in files else -1
            if idx < 0:
                files, idx = [path], 0
        self.files = files
        self._show_file(idx)

    def _show_file(self, idx: int):
        path = self.files[idx]
        try:
            img = read_image(path)
        except Exception as e:
            self.statusBar().showMessage(f"Gagal membaca {path.name}: {e}", 6000)
            return
        self.file_idx = idx
        t = guess_task(path)
        if t and t != self.task:
            self._set_task(t, rerun=False)
            self.statusBar().showMessage(f"Permasalahan otomatis diganti ke {TASKS[t]} (sesuai folder foto)", 5000)
        self._set_photo(img, path.name, path)

    def _step(self, delta: int):
        if self.source != "photo" or len(self.files) < 2:
            return
        idx = min(max(self.file_idx + delta, 0), len(self.files) - 1)
        if idx != self.file_idx:
            self._show_file(idx)

    def _on_view_clicked(self):
        if self.source == "photo" and self.photo is None:
            self._open_photo()

    def _open_dropped(self, paths: list[Path]):
        imgs = [p for p in paths if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        dirs = [p for p in paths if p.is_dir()]
        if len(imgs) > 1:
            self.files = sorted(imgs)
            self._show_file(0)
        elif imgs:
            self._open_path(imgs[0])
        elif dirs:
            self._open_path(dirs[0])
        else:
            self.statusBar().showMessage("Berkas tidak didukung — gunakan JPG, PNG, BMP, WEBP, atau TIFF.", 5000)

    def _paste(self):
        cb = QGuiApplication.clipboard()
        md = cb.mimeData()
        if md.hasUrls():
            paths = [Path(u.toLocalFile()) for u in md.urls() if u.isLocalFile()]
            if paths:
                self._open_dropped(paths)
                return
        if md.hasImage():
            img = cb.image()
            if not img.isNull():
                self.files, self.file_idx = [], -1
                self._set_photo(qimage_to_bgr(img), "Gambar dari clipboard")
                return
        self.statusBar().showMessage("Clipboard tidak berisi gambar.", 4000)

    def dragEnterEvent(self, e):
        if any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        e.acceptProposedAction()

    def dropEvent(self, e):
        self._open_dropped([Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()])

    # ------------------------------------------------------------------ kamera
    def _show_cam_message(self, text: str):
        for p in self.panels.values():
            p.show_image(None)
            p.set_placeholder(text)
            p.clear_result()
        self.steps.set_steps({})

    def _start_camera(self):
        self._stop_camera()
        if self.cameras is None or self._scan is not None:  # daftar kamera belum siap
            self._show_cam_message("Mencari kamera…")
            self._scan_cameras(start_after=True)
            return
        sel = self.cam_combo.currentData()
        if sel is None:
            self._show_cam_message("Tidak ada kamera terdeteksi.\nColokkan kamera lalu tekan ⟳ di panel kiri.")
            self._update_topbar()
            return
        self.live_preds.clear()
        self._seen = -1
        self._last_t = 0.0
        self.cam_fps = 0.0
        self.camera = CameraThread(*sel, parent=self)
        self.camera.failed.connect(self._on_camera_failed)
        self.camera.start()
        for m, p in self.panels.items():
            p.show_image(None)
            p.set_placeholder(f"Membuka {sel[1]}…")
            p.set_busy("Memuat model…" if self.task not in self.runners[m].ready else "Menunggu kamera…")
        self.steps.set_steps({})
        self._set_cam_button(True)
        self.cam_timer.start()
        self._update_topbar()

    def _stop_camera(self):
        self.cam_timer.stop()
        if self.camera is not None:
            self.camera.requestInterruption()
            self.camera.wait(3000)
            self.camera = None
        self.frame = None
        self._set_cam_button(False)

    def _toggle_camera(self):
        if self.camera is not None:
            self._stop_camera()
            self._show_cam_message("Kamera dihentikan.\nTekan ▶ Mulai kamera untuk menyalakan lagi.")
            self._update_topbar()
        else:
            self._start_camera()

    def _scan_cameras(self, start_after: bool):
        self._start_after_scan = self._start_after_scan or start_after
        if self._scan is not None:
            return  # pemindaian sedang berjalan
        self._filling_combo = True
        self.cam_combo.clear()
        self.cam_combo.addItem("Mencari kamera…")
        self._filling_combo = False
        self.cam_combo.setEnabled(False)
        self.cam_refresh.setEnabled(False)
        self._scan = CameraScanThread(self)
        self._scan.found.connect(self._on_cameras_found)
        self._scan.start()

    def _on_cameras_found(self, cams: list[tuple[int, str]]):
        self._scan.wait()
        self._scan = None
        self.cameras = cams
        names = [n for _, n in cams]
        self._filling_combo = True
        self.cam_combo.clear()
        for idx, name in cams:
            self.cam_combo.addItem(name, (idx, name))
            self.cam_combo.setItemData(self.cam_combo.count() - 1, f"{name} (indeks {idx})", Qt.ItemDataRole.ToolTipRole)
        if not cams:
            self.cam_combo.addItem("Tidak ada kamera terdeteksi")
        # pilihan: kamera sebelumnya > kamera fisik pertama (bukan virtual cam OBS/Elgato dll.) > kamera pertama
        if self._cam_name in names:
            sel = names.index(self._cam_name)
        else:
            sel = next((i for i, n in enumerate(names) if not is_virtual(n)), 0)
        self.cam_combo.setCurrentIndex(sel)
        self._filling_combo = False
        if cams:
            self._cam_name = names[sel]
        self.cam_combo.setEnabled(bool(cams))
        self.cam_refresh.setEnabled(True)
        self.statusBar().showMessage(f"{len(cams)} kamera ditemukan" if cams else "Tidak ada kamera terdeteksi", 4000)

        start, self._start_after_scan = self._start_after_scan, False
        if start and self.source == "camera":
            self._start_camera()
        self._update_topbar()

    def _refresh_cameras(self):
        running = self.camera is not None
        if running:
            self._stop_camera()
            self._show_cam_message("Mencari kamera…")
        self._scan_cameras(start_after=running)

    def _on_cam_changed(self, _):
        if self._filling_combo:
            return
        sel = self.cam_combo.currentData()
        if sel is not None:
            self._cam_name = sel[1]
        if self.camera is not None:
            self._start_camera()  # ganti kamera langsung saat menyala
        self._update_topbar()

    def _next_camera(self):
        n = self.cam_combo.count()
        if self.source == "camera" and self.cam_combo.isEnabled() and n > 1:
            self.cam_combo.setCurrentIndex((self.cam_combo.currentIndex() + 1) % n)

    def _on_camera_failed(self, msg: str):
        if self.sender() is not self.camera:
            return  # pesan dari thread kamera lama
        self._stop_camera()
        self._show_cam_message(msg)
        self.statusBar().showMessage(msg.replace("\n", " "), 8000)
        self._update_topbar()

    def _on_tick(self):
        got = self.camera.latest() if self.camera is not None else None
        if got is None or got[1] == self._seen:
            return
        frame, self._seen = got
        self.frame = frame
        now = time.perf_counter()
        if self._last_t:
            self.cam_fps = 0.9 * self.cam_fps + 0.1 / max(now - self._last_t, 1e-6)
        self._last_t = now

        mirror = self.mirror_chk.isChecked()
        for m in self._active():
            self.panels[m].show_image(frame, mirror)
            r = self.runners[m]
            if not r.busy:  # frame hanya dikirim jika model sedang menganggur
                r.submit(self._new_job(), self.task, frame)
        if now - self._last_top > 0.5:
            self._last_top = now
            self._update_topbar()

    def _snapshot(self):
        if self.source != "camera" or self.frame is None:
            return
        self.files, self.file_idx = [], -1
        self._set_photo(self.frame.copy(), f"Tangkapan kamera {datetime.now():%H:%M:%S}")

    # ------------------------------------------------------------------ hasil inferensi
    def _on_result(self, method: str, job: int, pred):
        if job < self._min_job or pred.task != self.task:
            return
        if self.source == "photo":
            if self.photo_jobs.get(method) != job:
                return
            self.preds[method] = pred
            gt = self.gt
        else:
            self.live_preds[method] = pred
            gt = None
        self.panels[method].set_prediction(pred, self._min_conf(method), gt)
        if method == "classic":
            self.steps.set_steps(pred.steps)

    def _on_error(self, method: str, job: int, msg: str):
        self.statusBar().showMessage(f"Error metode {METHODS[method]}: {msg}", 10000)
        if job >= self._min_job and (self.source == "camera" or self.photo_jobs.get(method) == job):
            self.panels[method].set_error(msg)

    def _on_loading(self, method: str, task: str):
        self.statusBar().showMessage(f"Memuat model {METHODS[method]} untuk {TASKS[task]}…")

    def _on_loaded(self, method: str, task: str, info: str):
        self.devices[method] = info
        self.device_label.setText("   ·   ".join(f"{METHODS[m]}: {d}" for m, d in self.devices.items()))
        self.statusBar().showMessage(f"Model {METHODS[method]} ({TASKS[task]}) siap", 3000)
        if task == self.task and self.source == "photo" and method in self.photo_jobs and method not in self.preds:
            self.panels[method].set_busy("Memproses…")

    # ------------------------------------------------------------------ simpan & topbar
    def _save(self):
        live = self.source == "camera"
        img = self.frame if live else self.photo
        preds = self.live_preds if live else self.preds
        methods = [m for m in self._active() if m in preds]
        if img is None or not methods:
            QMessageBox.information(self, "Simpan hasil", "Belum ada hasil untuk disimpan.")
            return
        img = img.copy()
        stem = self.photo_path.stem if (not live and self.photo_path) else f"hasil_{datetime.now():%Y%m%d_%H%M%S}"
        out_dir = config.RESULTS_DIR / "gui"
        out_dir.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Simpan hasil", str(out_dir / f"{stem}_hasil.png"),
                                              "PNG (*.png);;JPEG (*.jpg)")
        if not path:
            return
        dst = Path(path)
        if not dst.suffix:
            dst = dst.with_suffix(".png")
        saved = []
        for m in methods:
            out = dst if len(methods) == 1 else dst.with_name(f"{dst.stem}_{m}{dst.suffix}")
            dets = visible_detections(preds[m], self._min_conf(m))
            if render_annotated(img, dets, self.task, style.METHOD_COLORS[m]).save(str(out)):
                saved.append(out.name)
        if saved:
            self.statusBar().showMessage(f"Disimpan di {dst.parent}: {', '.join(saved)}", 8000)
        else:
            QMessageBox.warning(self, "Simpan hasil", f"Gagal menyimpan ke {dst}")

    def _update_topbar(self):
        if self.source == "camera":
            running = self.camera is not None
            self.top_title.setText("🔴  Kamera langsung" if running else "Kamera tidak aktif")
            name = self.camera.name if running else ""
            self.top_sub.setText(f"{name}  ·  {self.cam_fps:.0f} fps  ·  Spasi untuk ambil foto  ·  C untuk ganti kamera"
                                 if running else "Pilih kamera lalu tekan ▶ Mulai kamera di panel kiri")
            multi = False
        else:
            if self.photo is None:
                self.top_title.setText("Belum ada foto")
                self.top_sub.setText("Buka foto atau folder, seret & lepas ke jendela, atau tempel gambar (Ctrl+V)")
            else:
                self.top_title.setText(self.photo_name)
                parts = []
                if self.photo_path is not None:
                    try:
                        parts.append(str(self.photo_path.parent.relative_to(config.ROOT)))
                    except ValueError:
                        parts.append(str(self.photo_path.parent))
                h, w = self.photo.shape[:2]
                parts.append(f"{w}×{h}")
                parts.append(f"Label asli: {short_label(self.task, self.gt)}" if self.gt else "Label asli: tidak diketahui")
                self.top_sub.setText("   ·   ".join(parts))
            multi = len(self.files) > 1
        for w in (self.prev_btn, self.next_btn, self.counter):
            w.setVisible(multi)
        if multi:
            self.counter.setText(f"{self.file_idx + 1} / {len(self.files)}")
            self.prev_btn.setEnabled(self.file_idx > 0)
            self.next_btn.setEnabled(self.file_idx < len(self.files) - 1)

    def closeEvent(self, e):
        self._stop_camera()
        if self._scan is not None:
            self._scan.wait(3000)
        for r in self.runners.values():
            r.shutdown()
        super().closeEvent(e)


def run() -> int:
    # opencv-python di Linux mengarahkan Qt ke plugin Qt5 miliknya; buang supaya PySide6 memakai pluginnya sendiri
    if "cv2" in os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", ""):
        os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH")
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Pengenalan Objek")
    style.apply(app)
    win = MainWindow()
    screen = app.primaryScreen().availableGeometry()
    win.resize(min(1440, int(screen.width() * 0.92)), min(900, int(screen.height() * 0.9)))
    win.show()
    return app.exec()
