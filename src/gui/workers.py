"""Thread latar: pembacaan kamera dan inferensi model, supaya GUI tidak macet."""

import sys
import threading
import traceback
from collections import Counter
from pathlib import Path

import cv2
from PySide6.QtCore import QObject, QThread, Signal, Slot

from .predictor import device_info, load_model, run_model


VIRTUAL_HINTS = ("virtual", "obs", "droidcam", "snap camera", "xsplit", "manycam", "nvidia broadcast")


def open_camera(index: int):
    # Windows: hanya DirectShow -> cepat dibuka dan urutan indeksnya sama dengan daftar dari list_cameras()
    # (backend MSMF punya urutan sendiri, bisa membuka kamera yang salah)
    api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, api)
    if cap.isOpened() and cap.read()[0]:
        return cap
    cap.release()
    return None


def _dshow_names() -> list[str]:
    import comtypes

    comtypes.CoInitialize()  # dipanggil dari thread scan, yang butuh inisialisasi COM sendiri
    from pygrabber.dshow_graph import FilterGraph

    return FilterGraph().get_input_devices()


def _v4l2_cameras() -> list[tuple[int, str]]:
    out = []
    for d in Path("/sys/class/video4linux").glob("video*"):
        idx = d.name[5:]
        if not idx.isdigit():
            continue
        try:
            if int((d / "index").read_text()) != 0:  # node metadata dari kamera yang sama
                continue
        except (OSError, ValueError):
            pass
        name = (d / "name").read_text().strip() if (d / "name").is_file() else f"Kamera {idx}"
        out.append((int(idx), name))
    return sorted(out)


def list_cameras(max_probe: int = 6) -> list[tuple[int, str]]:
    """Daftar (indeks OpenCV, nama kamera). Nama diambil dari DirectShow (Windows) atau V4L2 (Linux);
    selain itu indeks 0..max_probe-1 dicoba dibuka satu per satu."""
    cams = None
    if sys.platform == "win32":
        try:
            cams = list(enumerate(_dshow_names()))  # indeks DirectShow = indeks cv2.CAP_DSHOW
        except Exception:
            traceback.print_exc()
    elif sys.platform.startswith("linux"):
        cams = _v4l2_cameras() or None
    if cams is None:
        cams = []
        for i in range(max_probe):
            cap = open_camera(i)
            if cap is not None:
                cap.release()
                cams.append((i, f"Kamera {i}"))
    # nama kembar (mis. dua webcam sejenis) diberi nomor
    seen = Counter(n for _, n in cams)
    count = Counter()
    labeled = []
    for i, n in cams:
        count[n] += 1
        labeled.append((i, f"{n} #{count[n]}" if seen[n] > 1 else n))
    return labeled


def is_virtual(name: str) -> bool:
    return any(h in name.lower() for h in VIRTUAL_HINTS)


class CameraScanThread(QThread):
    found = Signal(object)  # list[(indeks, nama)]

    def run(self):
        try:
            cams = list_cameras()
        except Exception:
            traceback.print_exc()
            cams = []
        self.found.emit(cams)


class CameraThread(QThread):
    """Membaca frame terus-menerus. GUI mengambil frame terbaru lewat latest(); frame lama dibuang
    sehingga tampilan tidak tertinggal walau GUI/inferensi lebih lambat dari kamera."""

    failed = Signal(str)

    def __init__(self, index: int, name: str = "", parent=None):
        super().__init__(parent)
        self.index = index
        self.name = name or f"Kamera {index}"
        self._lock = threading.Lock()
        self._frame = None
        self._count = 0

    def latest(self):
        with self._lock:
            return None if self._frame is None else (self._frame, self._count)

    def run(self):
        cap = open_camera(self.index)
        if cap is None:
            self.failed.emit(
                f"{self.name} tidak bisa dibuka.\n"
                "Pastikan kamera tidak dipakai aplikasi lain, atau pilih kamera lain."
            )
            return
        try:
            misses = 0
            while not self.isInterruptionRequested():
                ok, frame = cap.read()
                if not ok:
                    misses += 1
                    if misses > 50:
                        self.failed.emit("Kamera berhenti mengirim gambar.")
                        break
                    self.msleep(20)
                    continue
                misses = 0
                with self._lock:
                    self._frame = frame
                    self._count += 1
        finally:
            cap.release()


class _InferenceWorker(QObject):
    done = Signal(int, object)  # job, Prediction (None untuk job memuat model saja)
    failed = Signal(int, str)
    loading = Signal(str)  # task
    loaded = Signal(str, str)  # task, info device

    def __init__(self, method: str):
        super().__init__()
        self.method = method
        self.models = {}

    @Slot(int, str, object)
    def run(self, job, task, img):
        try:
            if task not in self.models:
                self.loading.emit(task)
                self.models[task] = load_model(task, self.method)
                self.loaded.emit(task, device_info(self.method))
            pred = None if img is None else run_model(self.models[task], task, self.method, img)
            self.done.emit(job, pred)
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(job, f"{type(e).__name__}: {e}")


class MethodRunner(QObject):
    """Satu thread inferensi per metode: klasik & YOLO berjalan paralel, job tiap metode diproses berurutan."""

    result = Signal(str, int, object)  # method, job, Prediction
    error = Signal(str, int, str)  # method, job, pesan
    loading = Signal(str, str)  # method, task
    loaded = Signal(str, str, str)  # method, task, info device
    _request = Signal(int, str, object)

    def __init__(self, method: str, parent=None):
        super().__init__(parent)
        self.method = method
        self.pending = 0
        self.ready: set[str] = set()  # task yang modelnya sudah dimuat
        self._thread = QThread()
        self._worker = _InferenceWorker(method)
        self._worker.moveToThread(self._thread)
        self._request.connect(self._worker.run)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.loading.connect(self._on_loading)
        self._worker.loaded.connect(self._on_loaded)
        self._thread.start()

    @property
    def busy(self) -> bool:
        return self.pending > 0

    def submit(self, job: int, task: str, img):
        self.pending += 1
        self._request.emit(job, task, img)

    def preload(self, task: str):
        if task not in self.ready:
            self.submit(-1, task, None)

    @Slot(int, object)
    def _on_done(self, job, pred):
        self.pending -= 1
        if pred is not None:
            self.result.emit(self.method, job, pred)

    @Slot(int, str)
    def _on_failed(self, job, msg):
        self.pending -= 1
        self.error.emit(self.method, job, msg)

    @Slot(str)
    def _on_loading(self, task):
        self.loading.emit(self.method, task)

    @Slot(str, str)
    def _on_loaded(self, task, info):
        self.ready.add(task)
        self.loaded.emit(self.method, task, info)

    def shutdown(self):
        self._thread.quit()
        if not self._thread.wait(8000):  # mis. sedang memuat model saat jendela ditutup
            self._thread.terminate()
            self._thread.wait(1000)
