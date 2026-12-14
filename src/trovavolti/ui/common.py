"""Utilità per l'interfaccia: lavoro in background, conversioni, formattazione in italiano."""

from __future__ import annotations

import logging
import threading
import traceback

from PIL import Image
from PySide6.QtCore import QObject, QProcess, QRunnable, QThreadPool, Signal
from PySide6.QtGui import QIcon, QImage
from PySide6.QtWidgets import QApplication, QStyle

log = logging.getLogger("trovavolti")


# -- lavoro in background ----------------------------------------------------------------
class TaskSignals(QObject):
    progress = Signal(object)
    done = Signal(object)
    failed = Signal(str)


class Task(QRunnable):
    """Esegue ``fn(task, *args)`` in un thread del pool; i risultati arrivano come segnali
    nel thread dell'interfaccia. ``task.cancelled`` è un Event che ``fn`` può controllare."""

    def __init__(self, fn, *args):
        super().__init__()
        self.setAutoDelete(False)
        self.fn = fn
        self.args = args
        self.signals = TaskSignals()
        self.cancelled = threading.Event()

    def cancel(self) -> None:
        self.cancelled.set()

    def run(self) -> None:
        try:
            result = self.fn(self, *self.args)
        except Exception as exc:
            log.error("errore in background:\n%s", traceback.format_exc())
            self._emit(self.signals.failed, str(exc) or exc.__class__.__name__)
        else:
            self._emit(self.signals.done, result)

    @staticmethod
    def _emit(signal, value) -> None:
        try:
            signal.emit(value)
        except RuntimeError:
            pass  # la finestra che aspettava il risultato è già stata chiusa


class TaskRunner(QObject):
    def __init__(self, max_threads: int = 3, parent=None):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(max_threads)
        self._tasks: set[Task] = set()

    def start(self, fn, *args, on_done=None, on_failed=None, on_progress=None) -> Task:
        task = Task(fn, *args)
        if on_progress:
            task.signals.progress.connect(on_progress)
        if on_done:
            task.signals.done.connect(on_done)
        if on_failed:
            task.signals.failed.connect(on_failed)
        task.signals.done.connect(lambda _=None, t=task: self._tasks.discard(t))
        task.signals.failed.connect(lambda _=None, t=task: self._tasks.discard(t))
        self._tasks.add(task)
        self.pool.start(task)
        return task

    def cancel_all(self) -> None:
        for t in list(self._tasks):
            t.cancel()

    def wait(self, msecs: int = -1) -> bool:
        return self.pool.waitForDone(msecs)


# -- conversioni ---------------------------------------------------------------------------
def pil_to_qimage(im: Image.Image) -> QImage:
    im = im.convert("RGB")
    data = im.tobytes()
    return QImage(data, im.width, im.height, im.width * 3, QImage.Format.Format_RGB888).copy()


def theme_icon(name: str, fallback: QStyle.StandardPixmap) -> QIcon:
    """Icona di sistema (SF Symbols su macOS) con ripiego sulle icone standard di Qt."""
    icon = QIcon.fromTheme(name)
    if icon.isNull():
        icon = QApplication.style().standardIcon(fallback)
    return icon


def reveal_in_finder(path: str) -> None:
    QProcess.startDetached("/usr/bin/open", ["-R", path])


def open_folder(path: str) -> None:
    QProcess.startDetached("/usr/bin/open", [path])


# -- formattazione -------------------------------------------------------------------------
def fmt_score(score: float) -> str:
    return f"{score:.2f}".replace(".", ",")


def fmt_count(n: int, singular: str, plural: str) -> str:
    return f"{n:,} {singular if n == 1 else plural}".replace(",", ".")


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "calcolo del tempo…"
    seconds = int(round(seconds))
    if seconds < 10:
        return "pochi secondi"
    if seconds < 60:
        return f"circa {seconds // 5 * 5 or 5} s"
    minutes, secs = divmod(seconds, 60)
    if minutes < 60:
        return f"circa {minutes} min {secs:02d} s" if minutes < 10 else f"circa {minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"circa {hours} h {minutes:02d} min"


def fmt_bytes(n: int) -> str:
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} KB"
    if n < 1024 ** 3:
        return f"{n / 1024 / 1024:.1f} MB".replace(".", ",")
    return f"{n / 1024 ** 3:.2f} GB".replace(".", ",")
