"""Visore: una foto dei risultati in grande, con il riquadro del volto trovato."""

from __future__ import annotations

import os

from PySide6.QtCore import QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPalette, QPixmap, QShortcut
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout,
                               QWidget)

from ..core.search import Match
from .common import TaskRunner, fmt_score, reveal_in_finder
from .results_view import draw_face_box, draw_score_badge, fit_rect
from .workers import run_full_image


class ImageCanvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(400, 300)
        self._pixmap: QPixmap | None = None
        self._match: Match | None = None
        self._message = ""

    def show_image(self, pm: QPixmap | None, match: Match, message: str = "") -> None:
        self._pixmap, self._match, self._message = pm, match, message
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        bg = self.palette().color(QPalette.ColorRole.Window).darker(115 if self._is_light() else 80)
        p.fillRect(self.rect(), bg)
        if self._pixmap is not None and self._match is not None:
            target = fit_rect(self._pixmap.deviceIndependentSize().toSize(), self.rect().adjusted(16, 16, -16, -16))
            p.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
            draw_face_box(p, target, self._match.bbox, width=3.0)
            draw_score_badge(p, target.topLeft() + QRectF(0, 0, 10, 10).bottomRight(), self._match.score, self.font())
        if self._message:
            p.setPen(self.palette().color(QPalette.ColorRole.PlaceholderText))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._message)

    def _is_light(self) -> bool:
        return self.palette().color(QPalette.ColorRole.Window).lightness() > 128


class PhotoViewer(QDialog):
    """Foto in grande. Frecce ← → per scorrere i risultati, Esc per chiudere."""

    def __init__(self, thumbs, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Foto")
        self.setModal(False)
        self.matches: list[Match] = []
        self.thumbs = thumbs
        self.i = 0
        self.runner = TaskRunner(max_threads=2, parent=self)
        self._cache: dict[str, QPixmap] = {}
        self._loading: set[str] = set()

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.canvas = ImageCanvas()
        lay.addWidget(self.canvas, 1)
        bar = QHBoxLayout()
        bar.setContentsMargins(14, 8, 14, 10)
        self.prev = QPushButton("◀︎")
        self.next = QPushButton("▶︎")
        self.prev.setToolTip("Foto precedente (←)")
        self.next.setToolTip("Foto successiva (→)")
        for b in (self.prev, self.next):
            b.setFixedWidth(44)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.prev.clicked.connect(lambda: self.go(self.i - 1))
        self.next.clicked.connect(lambda: self.go(self.i + 1))
        self.info = QLabel()
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.finder = QPushButton("Mostra nel Finder")
        self.finder.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.finder.clicked.connect(lambda: reveal_in_finder(self.matches[self.i].path))
        bar.addWidget(self.prev)
        bar.addWidget(self.next)
        bar.addSpacing(8)
        bar.addWidget(self.info, 1)
        bar.addWidget(self.finder)
        lay.addLayout(bar)

        QShortcut(QKeySequence(Qt.Key.Key_Left), self, lambda: self.go(self.i - 1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, lambda: self.go(self.i + 1))
        QShortcut(QKeySequence.StandardKey.Close, self, self.close)

        screen = self.screen().availableGeometry() if self.screen() else QRect(0, 0, 1400, 900)
        self.resize(QSize(int(screen.width() * 0.75), int(screen.height() * 0.85)))

    def set_matches(self, matches: list[Match], start: int) -> None:
        self.matches = list(matches)
        self.go(start)

    def go(self, i: int) -> None:
        if not self.matches:
            return
        self.i = max(0, min(len(self.matches) - 1, i))
        m = self.matches[self.i]
        self.prev.setEnabled(self.i > 0)
        self.next.setEnabled(self.i < len(self.matches) - 1)
        name = os.path.basename(m.path)
        self.setWindowTitle(name)
        size = f"{m.width} × {m.height}" if m.width else ""
        self.info.setText(f"<b>{name}</b> &nbsp; somiglianza {fmt_score(m.score)} &nbsp; "
                          f"<span style='color:gray'>{size} &nbsp; {self.i + 1} di {len(self.matches)}</span>")
        pm = self._cache.get(m.path)
        if pm is None:
            preview = self.thumbs.get(m.path)
            self.canvas.show_image(preview, m, "" if preview else "Caricamento…")
            self._load(m.path)
        else:
            self.canvas.show_image(pm, m)
        # precarica la successiva
        if self.i + 1 < len(self.matches):
            self._load(self.matches[self.i + 1].path)

    def _load(self, path: str) -> None:
        if path in self._cache or path in self._loading:
            return
        self._loading.add(path)
        self.runner.start(run_full_image, path, on_done=self._loaded, on_failed=self._failed)

    def _loaded(self, result: tuple[str, QImage]) -> None:
        path, image = result
        self._loading.discard(path)
        if len(self._cache) > 6:
            self._cache.pop(next(iter(self._cache)))
        self._cache[path] = QPixmap.fromImage(image)
        if self.matches[self.i].path == path:
            self.canvas.show_image(self._cache[path], self.matches[self.i])

    def _failed(self, message: str) -> None:
        m = self.matches[self.i]
        self.canvas.show_image(None, m, f"Impossibile aprire la foto:\n{message}")

    def closeEvent(self, event) -> None:
        self.runner.cancel_all()
        super().closeEvent(event)
