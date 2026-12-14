"""Lavori in background dell'interfaccia: analisi della cartella, foto di riferimento,
miniature, foto a grandezza piena, esportazione. Nessuno di questi gira nel thread della UI."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage, QPixmap

from ..config import THUMB_SIDE
from ..core.cache import CacheStore, FaceTable
from ..core.engine import Face, FaceEngine
from ..core.export import ExportReport, export_photos
from ..core.imageio import crop_face, load_image
from ..core.indexer import IndexResult, Indexer
from .common import Task, TaskRunner, pil_to_qimage


class EngineProvider:
    """Crea il motore una sola volta, al primo uso, in un thread di lavoro."""

    def __init__(self, provider: str = "cpu"):
        self.provider = provider
        self._lock = threading.Lock()
        self._engine: FaceEngine | None = None

    def get(self) -> FaceEngine:
        with self._lock:
            if self._engine is None:
                self._engine = FaceEngine(provider=self.provider)
            return self._engine


# -- analisi della cartella ----------------------------------------------------------------
@dataclass
class IndexOutcome:
    result: IndexResult
    table: FaceTable


def run_index(task: Task, engines: EngineProvider, root: str) -> IndexOutcome:
    engine = engines.get()
    with CacheStore() as store:
        result = Indexer(engine, store).index(
            root, on_progress=task.signals.progress.emit, should_stop=task.cancelled.is_set)
        table = store.load_faces(root, [e.path for e in result.entries])
    return IndexOutcome(result, table)


# -- foto di riferimento -------------------------------------------------------------------
@dataclass
class ReferenceOutcome:
    path: str
    preview: QImage  # foto ridotta per l'anteprima
    faces: list[Face]
    crops: list[QImage]  # miniatura di ogni volto


def run_reference(task: Task, engines: EngineProvider, path: str) -> ReferenceOutcome:
    img = load_image(path)
    faces = engines.get().analyze_image(img)
    faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    crops = [pil_to_qimage(crop_face(img.image, f.bbox, side=200)) for f in faces]
    preview = img.image.copy()
    preview.thumbnail((900, 900))
    return ReferenceOutcome(path, pil_to_qimage(preview), faces, crops)


# -- foto a grandezza piena (visore) ------------------------------------------------------
def run_full_image(task: Task, path: str, max_side: int = 2800) -> tuple[str, QImage]:
    return path, pil_to_qimage(load_image(path, max_side=max_side).image)


# -- esportazione --------------------------------------------------------------------------
def run_export(task: Task, paths: list[str], dest: str) -> ExportReport:
    return export_photos(paths, dest, on_progress=lambda d, t: task.signals.progress.emit((d, t)),
                         should_stop=task.cancelled.is_set)


# -- miniature -----------------------------------------------------------------------------
class ThumbnailLoader(QObject):
    """Miniature dei risultati: lette dalla cache (o, in mancanza, dalla foto) in background,
    tenute in memoria con politica LRU. ``loaded`` segnala quando una miniatura è pronta."""

    loaded = Signal(str)
    _ready = Signal(str, object, int)

    def __init__(self, parent=None, capacity: int = 800):
        super().__init__(parent)
        self.runner = TaskRunner(max_threads=2, parent=self)
        self.capacity = capacity
        self._cache: OrderedDict[str, QPixmap] = OrderedDict()
        self._pending: set[str] = set()
        self._generation = 0
        self._local = threading.local()
        self._ready.connect(self._on_ready)

    def get(self, path: str) -> QPixmap | None:
        pm = self._cache.get(path)
        if pm is not None:
            self._cache.move_to_end(path)
            return pm
        if path not in self._pending:
            self._pending.add(path)
            self.runner.start(self._load, path, self._generation)
        return None

    def clear(self) -> None:
        self._generation += 1
        self._cache.clear()
        self._pending.clear()

    def _load(self, task: Task, path: str, generation: int) -> None:
        image = None
        try:
            store = getattr(self._local, "store", None)
            if store is None:
                store = self._local.store = CacheStore()
            data = store.thumbnail(path)
            if data:
                image = QImage.fromData(data)
            if image is None or image.isNull():
                im = load_image(path, max_side=THUMB_SIDE).image
                image = pil_to_qimage(im)
        except Exception:
            image = None
        try:
            self._ready.emit(path, image, generation)
        except RuntimeError:
            pass  # interfaccia già chiusa

    def _on_ready(self, path: str, image, generation: int) -> None:
        if generation != self._generation:
            return
        self._pending.discard(path)
        if image is None or image.isNull():
            image = QImage(8, 8, QImage.Format.Format_RGB888)
            image.fill(0x808080)
        self._cache[path] = QPixmap.fromImage(image)
        while len(self._cache) > self.capacity:
            self._cache.popitem(last=False)
        self.loaded.emit(path)

