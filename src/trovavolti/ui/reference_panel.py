"""Pannello di sinistra: persona cercata (volti della foto di riferimento) e album."""

from __future__ import annotations

import os

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (QFrame, QLabel, QListView, QListWidget, QListWidgetItem, QPushButton,
                               QSizePolicy, QVBoxLayout, QWidget)

from .common import fmt_count


def rounded_pixmap(pm: QPixmap, side: int, radius: float, dpr: float) -> QPixmap:
    out = QPixmap(int(side * dpr), int(side * dpr))
    out.setDevicePixelRatio(dpr)
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, side, side), radius, radius)
    p.setClipPath(path)
    p.drawPixmap(QRectF(0, 0, side, side), pm, QRectF(pm.rect()))
    p.end()
    return out


class FaceDropArea(QFrame):
    """Volto selezionato in grande, oppure l'invito a trascinare una foto."""

    clicked = Signal()
    SIDE = 208

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(self.SIDE + 8, self.SIDE + 8)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pixmap: QPixmap | None = None
        self._message = "Trascina qui una foto\ndella persona da cercare\n\noppure fai clic\nper sceglierla"
        self.setToolTip("Foto di riferimento: trascinala qui o fai clic per sceglierla")

    def set_face(self, pm: QPixmap | None) -> None:
        self._pixmap = pm
        self.update()

    def set_message(self, text: str) -> None:
        self._message = text
        self._pixmap = None
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(4, 4, self.SIDE, self.SIDE)
        pal = self.palette()
        if self._pixmap is not None:
            p.drawPixmap(r.topLeft(), rounded_pixmap(self._pixmap, self.SIDE, 14, self.devicePixelRatioF()))
            return
        pen = QPen(pal.color(QPalette.ColorRole.Mid), 1.5, Qt.PenStyle.DashLine)
        p.setPen(pen)
        fill = QColor(pal.color(QPalette.ColorRole.Mid))
        fill.setAlpha(25)
        p.setBrush(fill)
        p.drawRoundedRect(r, 14, 14)
        p.setPen(pal.color(QPalette.ColorRole.PlaceholderText))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, self._message)


def section_title(text: str) -> QLabel:
    label = QLabel(text.upper())
    f = label.font()
    f.setPointSizeF(f.pointSizeF() * 0.85)
    f.setBold(True)
    f.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 104)
    label.setFont(f)
    label.setForegroundRole(QPalette.ColorRole.PlaceholderText)
    return label


class ReferencePanel(QWidget):
    face_selected = Signal(int)
    choose_reference = Signal()
    show_errors = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(248)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(8)

        lay.addWidget(section_title("Persona cercata"))
        self.drop = FaceDropArea()
        self.drop.clicked.connect(self.choose_reference)
        lay.addWidget(self.drop, 0, Qt.AlignmentFlag.AlignHCenter)

        self.ref_label = QLabel()
        self.ref_label.setWordWrap(True)
        self.ref_label.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        lay.addWidget(self.ref_label)

        self.faces_hint = QLabel()
        self.faces_hint.setWordWrap(True)
        lay.addWidget(self.faces_hint)

        self.faces = QListWidget()
        self.faces.setViewMode(QListView.ViewMode.IconMode)
        self.faces.setIconSize(QSize(56, 56))
        self.faces.setGridSize(QSize(64, 64))
        self.faces.setMovement(QListView.Movement.Static)
        self.faces.setResizeMode(QListView.ResizeMode.Adjust)
        self.faces.setFrameShape(QFrame.Shape.NoFrame)
        self.faces.setMaximumHeight(140)
        self.faces.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.faces.setStyleSheet("QListWidget { background: transparent; }")
        self.faces.currentRowChanged.connect(self._row_changed)
        lay.addWidget(self.faces)

        lay.addSpacing(10)
        lay.addWidget(section_title("Album"))
        self.folder_name = QLabel("Nessuna cartella")
        f = self.folder_name.font()
        f.setBold(True)
        self.folder_name.setFont(f)
        self.folder_name.setWordWrap(True)
        lay.addWidget(self.folder_name)
        self.folder_path = QLabel()
        self.folder_path.setWordWrap(True)
        self.folder_path.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self.folder_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.folder_path)
        self.folder_stats = QLabel()
        self.folder_stats.setWordWrap(True)
        lay.addWidget(self.folder_stats)
        self.errors_button = QPushButton()
        self.errors_button.setFlat(True)
        self.errors_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.errors_button.setStyleSheet("QPushButton { text-align: left; color: palette(link); padding: 0; }")
        self.errors_button.clicked.connect(self.show_errors)
        self.errors_button.hide()
        lay.addWidget(self.errors_button)
        lay.addStretch(1)

        self._crops: list[QPixmap] = []
        self.clear_reference()

    # -- persona -----------------------------------------------------------------------------
    def clear_reference(self, message: str | None = None) -> None:
        self._crops = []
        self.faces.blockSignals(True)
        self.faces.clear()
        self.faces.blockSignals(False)
        self.faces.hide()
        self.faces_hint.hide()
        self.ref_label.setText("")
        if message:
            self.drop.set_message(message)
        else:
            self.drop.set_message("Trascina qui una foto\ndella persona da cercare\n\noppure fai clic\nper sceglierla")

    def set_loading(self, path: str) -> None:
        self.clear_reference("Cerco i volti\nnella foto…")
        self.ref_label.setText(os.path.basename(path))

    def set_faces(self, path: str, crops: list[QPixmap]) -> None:
        self._crops = crops
        self.ref_label.setText(os.path.basename(path))
        self.faces.blockSignals(True)
        self.faces.clear()
        for i, pm in enumerate(crops):
            item = QListWidgetItem(QIcon(pm), "")
            item.setToolTip(f"Volto {i + 1}")
            self.faces.addItem(item)
        self.faces.blockSignals(False)
        if not crops:
            self.drop.set_message("Nessun volto trovato\nin questa foto.\n\nProva con un'altra.")
            return
        many = len(crops) > 1
        self.faces.setVisible(many)
        self.faces_hint.setVisible(many)
        if many:
            self.faces_hint.setText(f"{len(crops)} volti nella foto: fai clic su quello da cercare.")
            self.drop.set_message("Scegli qui sotto\nil volto da cercare")
        else:
            self.select_face(0)

    def select_face(self, i: int) -> None:
        if 0 <= i < len(self._crops):
            self.faces.setCurrentRow(i)
            self._row_changed(i)

    def _row_changed(self, i: int) -> None:
        if 0 <= i < len(self._crops):
            self.drop.set_face(self._crops[i])
            self.face_selected.emit(i)

    # -- album -------------------------------------------------------------------------------
    def set_folder(self, path: str | None) -> None:
        if not path:
            self.folder_name.setText("Nessuna cartella")
            self.folder_path.setText("")
        else:
            self.folder_name.setText(os.path.basename(path.rstrip("/")) or path)
            self.folder_path.setText(path.replace(os.path.expanduser("~"), "~", 1))
        self.folder_stats.setText("")
        self.set_errors(0)

    def set_stats(self, photos: int, faces: int, partial: bool = False) -> None:
        text = f"{fmt_count(photos, 'foto', 'foto')} · {fmt_count(faces, 'volto', 'volti')}"
        if partial:
            text += "\n(analisi incompleta)"
        self.folder_stats.setText(text)

    def set_errors(self, n: int) -> None:
        self.errors_button.setVisible(n > 0)
        self.errors_button.setText(f"⚠︎ {fmt_count(n, 'foto non leggibile', 'foto non leggibili')}…")
