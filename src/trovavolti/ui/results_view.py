"""Griglia dei risultati: modello con soglia, delegate che disegna miniatura, riquadro e punteggio."""

from __future__ import annotations

import os

from PySide6.QtCore import (QAbstractListModel, QModelIndex, QPointF, QRect, QRectF, QSize, Qt,
                            Signal)
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import QAbstractItemView, QListView, QStyle, QStyledItemDelegate

from ..core.search import Match, filter_by_threshold
from .common import fmt_score
from .workers import ThumbnailLoader

MATCH_ROLE = Qt.ItemDataRole.UserRole + 1

BOX_COLOR = QColor(255, 214, 10)  # giallo sistema macOS: visibile su quasi ogni foto


class ResultsModel(QAbstractListModel):
    """Tutte le foto ordinate per somiglianza; ne mostra solo il prefisso sopra soglia.
    Cambiare soglia inserisce o toglie righe in fondo: nessun ricalcolo."""

    def __init__(self, thumbs: ThumbnailLoader, parent=None):
        super().__init__(parent)
        self.thumbs = thumbs
        self._all: list[Match] = []
        self._row_of: dict[str, int] = {}
        self._count = 0
        self._threshold = 0.0
        thumbs.loaded.connect(self._thumbnail_loaded)

    # -- dati ------------------------------------------------------------------------------
    def set_matches(self, matches: list[Match], threshold: float) -> None:
        self.beginResetModel()
        self._all = list(matches)
        self._row_of = {m.path: i for i, m in enumerate(self._all)}
        self._threshold = threshold
        self._count = len(filter_by_threshold(self._all, threshold))
        self.endResetModel()

    def clear(self) -> None:
        self.set_matches([], self._threshold)

    def set_threshold(self, threshold: float) -> None:
        self._threshold = threshold
        new = len(filter_by_threshold(self._all, threshold))
        old = self._count
        if new > old:
            self.beginInsertRows(QModelIndex(), old, new - 1)
            self._count = new
            self.endInsertRows()
        elif new < old:
            self.beginRemoveRows(QModelIndex(), new, old - 1)
            self._count = new
            self.endRemoveRows()

    def total(self) -> int:
        return len(self._all)

    def visible(self) -> list[Match]:
        return self._all[: self._count]

    def match_at(self, row: int) -> Match:
        return self._all[row]

    # -- Qt --------------------------------------------------------------------------------
    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else self._count

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or index.row() >= self._count:
            return None
        m = self._all[index.row()]
        if role == MATCH_ROLE:
            return m
        if role == Qt.ItemDataRole.DisplayRole:
            return os.path.basename(m.path)
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"{m.path}\nSomiglianza: {fmt_score(m.score)}"
        return None

    def _thumbnail_loaded(self, path: str) -> None:
        row = self._row_of.get(path)
        if row is not None and row < self._count:
            idx = self.index(row)
            self.dataChanged.emit(idx, idx, [Qt.ItemDataRole.DecorationRole])


def fit_rect(size: QSize, bounds: QRect) -> QRectF:
    """Rettangolo con le proporzioni di ``size``, centrato e contenuto in ``bounds``."""
    if size.width() <= 0 or size.height() <= 0:
        return QRectF(bounds)
    scale = min(bounds.width() / size.width(), bounds.height() / size.height())
    w, h = size.width() * scale, size.height() * scale
    return QRectF(bounds.x() + (bounds.width() - w) / 2, bounds.y() + (bounds.height() - h) / 2, w, h)


def draw_face_box(painter: QPainter, image_rect: QRectF, bbox, width: float = 2.0) -> None:
    x1, y1, x2, y2 = bbox
    box = QRectF(image_rect.x() + x1 * image_rect.width(), image_rect.y() + y1 * image_rect.height(),
                 (x2 - x1) * image_rect.width(), (y2 - y1) * image_rect.height())
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(0, 0, 0, 110), width + 2))
    painter.drawRoundedRect(box, 3, 3)
    painter.setPen(QPen(BOX_COLOR, width))
    painter.drawRoundedRect(box, 3, 3)


def draw_score_badge(painter: QPainter, anchor: QPointF, score: float, font: QFont) -> None:
    text = fmt_score(score)
    f = QFont(font)
    f.setBold(True)
    fm = QFontMetrics(f)
    w, h = fm.horizontalAdvance(text) + 12, fm.height() + 4
    rect = QRectF(anchor.x(), anchor.y(), w, h)
    path = QPainterPath()
    path.addRoundedRect(rect, h / 2, h / 2)
    painter.fillPath(path, QColor(0, 0, 0, 165))
    painter.setFont(f)
    painter.setPen(QColor(255, 255, 255))
    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


class ResultDelegate(QStyledItemDelegate):
    CELL = QSize(206, 232)
    PAD = 8

    def __init__(self, thumbs: ThumbnailLoader, parent=None):
        super().__init__(parent)
        self.thumbs = thumbs

    def sizeHint(self, option, index) -> QSize:
        return self.CELL

    def paint(self, painter: QPainter, option, index) -> None:
        m: Match | None = index.data(MATCH_ROLE)
        if m is None:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        pal: QPalette = option.palette
        card = QRectF(option.rect.adjusted(4, 4, -4, -4))
        selected = bool(option.state & QStyle.StateFlag.State_Selected)

        if selected:
            hl = QColor(pal.color(QPalette.ColorRole.Highlight))
            hl.setAlpha(70)
            painter.setPen(QPen(pal.color(QPalette.ColorRole.Highlight), 2))
            painter.setBrush(hl)
            painter.drawRoundedRect(card.adjusted(1, 1, -1, -1), 10, 10)

        side = int(card.width()) - 2 * self.PAD
        img_bounds = QRect(int(card.x()) + self.PAD, int(card.y()) + self.PAD, side, side)
        pm = self.thumbs.get(m.path)
        if pm is not None:
            target = fit_rect(pm.deviceIndependentSize().toSize(), img_bounds)
            clip = QPainterPath()
            clip.addRoundedRect(target, 6, 6)
            painter.setClipPath(clip)
            painter.drawPixmap(target, pm, QRectF(pm.rect()))
            painter.setClipping(False)
            draw_face_box(painter, target, m.bbox)
            badge_anchor = QPointF(target.x() + 6, target.y() + 6)
        else:
            placeholder = QColor(pal.color(QPalette.ColorRole.Mid))
            placeholder.setAlpha(60)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(placeholder)
            painter.drawRoundedRect(QRectF(img_bounds), 6, 6)
            badge_anchor = QPointF(img_bounds.x() + 6, img_bounds.y() + 6)
        draw_score_badge(painter, badge_anchor, m.score, option.font)

        text_rect = QRect(int(card.x()) + self.PAD, img_bounds.bottom() + 6,
                          side, int(card.bottom()) - img_bounds.bottom() - 6)
        painter.setFont(option.font)
        painter.setPen(pal.color(QPalette.ColorRole.Text))
        name = QFontMetrics(option.font).elidedText(os.path.basename(m.path), Qt.TextElideMode.ElideMiddle, side)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, name)
        painter.restore()


class ResultsView(QListView):
    activated_match = Signal(int)  # doppio clic / Invio

    def __init__(self, model: ResultsModel, thumbs: ThumbnailLoader, parent=None):
        super().__init__(parent)
        self.setModel(model)
        self.setItemDelegate(ResultDelegate(thumbs, self))
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setUniformItemSizes(True)
        self.setGridSize(ResultDelegate.CELL)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.verticalScrollBar().setSingleStep(24)
        self.setFrameShape(QListView.Shape.NoFrame)
        self.setMouseTracking(True)
        self.setSpacing(0)
        self.doubleClicked.connect(lambda idx: self.activated_match.emit(idx.row()))

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space) and self.currentIndex().isValid():
            self.activated_match.emit(self.currentIndex().row())
            return
        super().keyPressEvent(event)

    def selected_rows(self) -> list[int]:
        return sorted(i.row() for i in self.selectionModel().selectedIndexes())
