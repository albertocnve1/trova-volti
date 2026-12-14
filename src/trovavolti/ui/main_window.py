"""Finestra principale."""

from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QKeySequence, QPalette, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QFileDialog, QFrame,
                               QHBoxLayout, QLabel, QListWidget, QMainWindow, QMenu, QMessageBox,
                               QProgressBar, QProgressDialog, QPushButton, QSizePolicy, QSlider,
                               QStackedWidget, QStyle, QToolBar, QVBoxLayout, QWidget)

from ..config import (APP_NAME, APP_VERSION, DEFAULT_THRESHOLD, MAX_THRESHOLD, MIN_THRESHOLD,
                      SUPPORTED_EXTENSIONS, data_dir)
from ..core.cache import CacheStore, FaceTable
from ..core.export import ExportReport
from ..core.indexer import Progress
from ..core.search import search
from .common import (TaskRunner, fmt_bytes, fmt_count, fmt_duration, fmt_score, open_folder,
                     reveal_in_finder, theme_icon)
from .reference_panel import ReferencePanel
from .results_view import ResultsModel, ResultsView
from .viewer import PhotoViewer
from .workers import (EngineProvider, IndexOutcome, ReferenceOutcome, ThumbnailLoader, run_export,
                      run_index, run_reference)

IMAGE_FILTER = "Foto ({})".format(" ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS)))


class ProgressPanel(QFrame):
    """Barra in fondo: foto analizzate / totali, tempo stimato, Annulla."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 8, 16, 10)
        lay.setSpacing(12)
        self.label = QLabel()
        self.label.setMinimumWidth(260)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.eta = QLabel()
        self.eta.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self.eta.setMinimumWidth(150)
        self.cancel = QPushButton("Annulla")
        lay.addWidget(self.label)
        lay.addWidget(self.bar, 1)
        lay.addWidget(self.eta)
        lay.addWidget(self.cancel)

    def start(self, text: str) -> None:
        self.label.setText(text)
        self.bar.setRange(0, 0)
        self.eta.setText("")
        self.cancel.setEnabled(True)
        self.show()

    def update_progress(self, p: Progress) -> None:
        if p.total == 0:
            self.bar.setRange(0, 0)
            self.label.setText("Controllo delle foto…")
            return
        self.bar.setRange(0, p.total)
        self.bar.setValue(p.done)
        text = f"Analisi: {p.done:,} / {p.total:,} foto".replace(",", ".")
        if p.cached:
            text += f"  ({p.cached:,} già in cache)".replace(",", ".")
        self.label.setText(text)
        self.eta.setText("" if p.done >= p.total else f"Tempo rimanente: {fmt_duration(p.eta)}")


class MainWindow(QMainWindow):
    def __init__(self, provider: str = "cpu"):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setUnifiedTitleAndToolBarOnMac(True)
        self.setAcceptDrops(True)
        self.settings = QSettings()

        self.engines = EngineProvider(provider)
        self.runner = TaskRunner(max_threads=3, parent=self)
        self.thumbs = ThumbnailLoader(self)

        # stato
        self.root: str | None = None
        self.table: FaceTable | None = None
        self.photo_total: int | None = None
        self.index_task = None
        self.reference: ReferenceOutcome | None = None
        self.ref_embedding: np.ndarray | None = None
        self.threshold = DEFAULT_THRESHOLD
        self.errors: list[tuple[str, str]] = []
        self.viewer: PhotoViewer | None = None

        self._build_toolbar()
        self._build_central()
        self._build_menus()
        self._refresh_placeholder()
        geometry = self.settings.value("geometry")
        if geometry is None or not self.restoreGeometry(geometry):
            self.resize(1180, 760)

    # -- costruzione -----------------------------------------------------------------------
    def _build_toolbar(self) -> None:
        tb = QToolBar("Barra principale")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(tb)
        self.act_folder = QAction(theme_icon("folder-open", QStyle.StandardPixmap.SP_DirOpenIcon),
                                  "Scegli cartella…", self)
        self.act_folder.setShortcut(QKeySequence.StandardKey.Open)
        self.act_folder.triggered.connect(self.choose_folder)
        self.act_reference = QAction(theme_icon("document-open", QStyle.StandardPixmap.SP_FileIcon),
                                     "Foto di riferimento…", self)
        self.act_reference.setShortcut(QKeySequence("Ctrl+R"))
        self.act_reference.triggered.connect(self.choose_reference)
        tb.addAction(self.act_folder)
        tb.addAction(self.act_reference)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        self.act_clear = QAction(theme_icon("edit-clear", QStyle.StandardPixmap.SP_TrashIcon),
                                 "Svuota cache…", self)
        self.act_clear.setToolTip("Cancella le impronte e le miniature salvate di tutte le cartelle")
        self.act_clear.triggered.connect(self.clear_cache)
        tb.addAction(self.act_clear)
        self.toolbar = tb

    def _build_menus(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu("File")
        file_menu.addAction(self.act_folder)
        file_menu.addAction(self.act_reference)
        file_menu.addSeparator()
        self.act_export = QAction("Esporta le foto trovate…", self)
        self.act_export.setShortcut(QKeySequence("Ctrl+E"))
        self.act_export.triggered.connect(self.export_results)
        self.act_reveal = QAction("Mostra nel Finder", self)
        self.act_reveal.setShortcut(QKeySequence("Ctrl+Shift+R"))
        self.act_reveal.triggered.connect(self.reveal_selected)
        file_menu.addAction(self.act_export)
        file_menu.addAction(self.act_reveal)
        file_menu.addSeparator()
        file_menu.addAction(self.act_clear)
        self.act_open_cache = QAction("Mostra la cartella della cache", self)
        self.act_open_cache.triggered.connect(lambda: open_folder(str(data_dir())))
        file_menu.addAction(self.act_open_cache)
        about = QAction(f"Informazioni su {APP_NAME}", self)
        about.setMenuRole(QAction.MenuRole.AboutRole)
        about.triggered.connect(self.show_about)
        bar.addMenu("Aiuto").addAction(about)

    def _build_central(self) -> None:
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.panel = ReferencePanel()
        self.panel.face_selected.connect(self.on_face_selected)
        self.panel.choose_reference.connect(self.choose_reference)
        self.panel.show_errors.connect(self.show_errors)
        body.addWidget(self.panel)
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setFrameShadow(QFrame.Shadow.Plain)
        sep.setForegroundRole(QPalette.ColorRole.Mid)
        body.addWidget(sep)

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        self.header = QWidget()
        hl = QHBoxLayout(self.header)
        hl.setContentsMargins(16, 10, 16, 8)
        self.summary = QLabel()
        f = self.summary.font()
        f.setPointSizeF(f.pointSizeF() * 1.15)
        f.setBold(True)
        self.summary.setFont(f)
        hl.addWidget(self.summary)
        hl.addStretch(1)
        sens = QLabel("Sensibilità")
        sens.setToolTip("Più a destra = più foto (soglia più bassa).\nPiù a sinistra = solo le più somiglianti.")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(round(MIN_THRESHOLD * 100), round(MAX_THRESHOLD * 100))
        self.slider.setInvertedAppearance(True)  # a destra soglia più bassa = più risultati
        self.slider.setInvertedControls(True)
        self.slider.setValue(round(DEFAULT_THRESHOLD * 100))
        self.slider.setFixedWidth(180)
        self.slider.setToolTip(sens.toolTip())
        self.slider.valueChanged.connect(self.on_threshold_changed)
        self.threshold_label = QLabel()
        self.threshold_label.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self.threshold_label.setMinimumWidth(78)
        self.btn_reveal = QPushButton("Mostra nel Finder")
        self.btn_reveal.clicked.connect(self.reveal_selected)
        self.btn_export = QPushButton("Esporta…")
        self.btn_export.setToolTip("Copia le foto trovate in una cartella a scelta (gli originali non vengono toccati)")
        self.btn_export.clicked.connect(self.export_results)
        hl.addWidget(sens)
        hl.addWidget(self.slider)
        hl.addWidget(self.threshold_label)
        hl.addSpacing(10)
        hl.addWidget(self.btn_reveal)
        hl.addWidget(self.btn_export)
        self.header_layout = hl
        right.addWidget(self.header)

        self.model = ResultsModel(self.thumbs, self)
        self.view = ResultsView(self.model, self.thumbs)
        self.view.activated_match.connect(self.open_viewer)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._grid_menu)
        self.view.selectionModel().selectionChanged.connect(lambda *_: self._update_actions())
        self.placeholder = QLabel()
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.placeholder.setWordWrap(True)
        self.placeholder.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        pf = self.placeholder.font()
        pf.setPointSizeF(pf.pointSizeF() * 1.2)
        self.placeholder.setFont(pf)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.placeholder)
        self.stack.addWidget(self.view)
        right.addWidget(self.stack, 1)
        body.addLayout(right, 1)
        outer.addLayout(body, 1)

        self.progress = ProgressPanel()
        self.progress.cancel.clicked.connect(self.cancel_index)
        self.progress.hide()
        outer.addWidget(self.progress)
        self.setCentralWidget(central)

    # -- cartella ----------------------------------------------------------------------------
    def choose_folder(self) -> None:
        start = self.settings.value("last_folder", os.path.expanduser("~/Pictures"))
        path = QFileDialog.getExistingDirectory(self, "Scegli la cartella delle foto", start)
        if path:
            self.open_folder(path)

    def open_folder(self, path: str) -> None:
        path = os.path.abspath(path)
        self.settings.setValue("last_folder", path)
        if self.index_task is not None:
            self.index_task.cancel()
        self.root = path
        self.table = None
        self.photo_total: int | None = None
        self.model.clear()
        self.thumbs.clear()
        self.setWindowTitle(f"{APP_NAME} — {os.path.basename(path) or path}")
        self.panel.set_folder(path)
        self.progress.start("Cerco le foto nella cartella…")
        task = self.runner.start(run_index, self.engines, path,
                                 on_progress=self._on_index_progress,
                                 on_done=self._on_index_done, on_failed=self._on_index_failed)
        self.index_task = task
        self.errors = []
        self._refresh_placeholder()

    def cancel_index(self) -> None:
        if self.index_task is not None:
            self.index_task.cancel()
            self.progress.cancel.setEnabled(False)
            self.progress.label.setText("Annullamento…")

    def _is_current(self) -> bool:
        return self.sender() is not None and self.index_task is not None and \
            self.sender() is self.index_task.signals

    def _on_index_progress(self, p: Progress) -> None:
        if self._is_current() and not self.index_task.cancelled.is_set():
            self.progress.update_progress(p)

    def _on_index_done(self, outcome: IndexOutcome) -> None:
        if not self._is_current():
            return
        self.index_task = None
        self.progress.hide()
        self.table = outcome.table
        r = outcome.result
        self.photo_total = len(r.entries)
        self.panel.set_stats(len(r.entries), outcome.table.face_count, partial=r.cancelled)
        self.panel.set_errors(len(r.errors))
        self.errors = r.errors
        if r.cancelled:
            self.statusBar().showMessage(
                "Analisi annullata: risultati parziali. Le foto già analizzate restano in cache.", 8000)
        else:
            self.statusBar().showMessage(
                f"Analisi completata in {r.elapsed:.1f} s".replace(".", ",")
                + (f" · {r.analyzed} foto analizzate, {r.cached} dalla cache" if r.analyzed else " · tutto dalla cache"),
                8000)
        self.run_search()

    def _on_index_failed(self, message: str) -> None:
        if not self._is_current():
            return
        self.index_task = None
        self.progress.hide()
        QMessageBox.critical(self, APP_NAME, f"L'analisi della cartella non è riuscita.\n\n{message}")
        self._refresh_placeholder()

    # -- riferimento ------------------------------------------------------------------------
    def choose_reference(self) -> None:
        start = self.settings.value("last_reference_dir", os.path.expanduser("~/Pictures"))
        path, _ = QFileDialog.getOpenFileName(self, "Scegli la foto della persona da cercare", start, IMAGE_FILTER)
        if path:
            self.open_reference(path)

    def open_reference(self, path: str) -> None:
        self.settings.setValue("last_reference_dir", os.path.dirname(path))
        self.reference = None
        self.ref_embedding = None
        self.model.clear()
        self.panel.set_loading(path)
        self.runner.start(run_reference, self.engines, path,
                          on_done=self._on_reference_done, on_failed=self._on_reference_failed)
        self._refresh_placeholder()

    def _on_reference_done(self, ref: ReferenceOutcome) -> None:
        self.reference = ref
        crops = [QPixmap.fromImage(img) for img in ref.crops]
        self.panel.set_faces(ref.path, crops)
        self._refresh_placeholder()

    def _on_reference_failed(self, message: str) -> None:
        self.panel.clear_reference("Impossibile leggere\nquesta foto.")
        QMessageBox.warning(self, APP_NAME, f"Non riesco a leggere la foto di riferimento.\n\n{message}")

    def on_face_selected(self, i: int) -> None:
        if self.reference is None or not (0 <= i < len(self.reference.faces)):
            return
        self.ref_embedding = self.reference.faces[i].embedding
        self.run_search()

    # -- ricerca ----------------------------------------------------------------------------
    def run_search(self) -> None:
        if self.table is None or self.ref_embedding is None:
            self.model.clear()
        else:
            self.model.set_matches(search(self.table, self.ref_embedding), self.threshold)
            self.view.scrollToTop()
        self._refresh_placeholder()

    def _refresh_placeholder(self) -> None:
        shown = self.model.rowCount()
        indexing = self.index_task is not None
        if self.root is None:
            msg = "Scegli una cartella di foto per iniziare,\noppure trascinala nella finestra."
        elif self.table is not None and self.photo_total == 0:
            msg = "In questa cartella non ci sono foto JPG, PNG, WEBP o HEIC."
        elif self.table is not None and self.table.face_count == 0 and not indexing:
            msg = "Nessun volto trovato nelle foto di questa cartella."
        elif self.reference is None:
            msg = "Ora scegli una foto della persona da cercare,\noppure trascinala nella finestra."
            if indexing:
                msg += "\n\nIntanto analizzo la cartella."
        elif not self.reference.faces:
            msg = "Nella foto di riferimento non c'è nessun volto.\nScegline un'altra."
        elif self.ref_embedding is None:
            msg = "Fai clic sul volto da cercare, a sinistra."
        elif self.table is None:
            msg = "Analisi della cartella in corso…\n\nI risultati compariranno alla fine."
        elif shown == 0:
            msg = ("Nessuna foto trovata con questa sensibilità.\n"
                   "Sposta il cursore «Sensibilità» verso destra per vederne di più.")
        else:
            msg = ""
        self.stack.setCurrentIndex(0 if msg else 1)
        self.placeholder.setText(msg)
        if self.ref_embedding is not None and self.table is not None:
            total = self.table.photo_count
            self.summary.setText(f"{fmt_count(shown, 'foto trovata', 'foto trovate')}"
                                 f" su {fmt_count(total, 'foto con volti', 'foto con volti')}")
        else:
            self.summary.setText("Risultati")
        self.threshold_label.setText(f"soglia {fmt_score(self.threshold)}")
        self._update_actions()

    def _update_actions(self) -> None:
        has_results = self.model.rowCount() > 0
        self.btn_export.setEnabled(has_results)
        self.act_export.setEnabled(has_results)
        has_sel = bool(self.view.selectionModel().selectedIndexes()) or self.view.currentIndex().isValid()
        self.btn_reveal.setEnabled(has_results and has_sel)
        self.act_reveal.setEnabled(has_results and has_sel)
        self.act_clear.setEnabled(self.index_task is None)

    # -- soglia -----------------------------------------------------------------------------
    def on_threshold_changed(self, value: int) -> None:
        self.threshold = value / 100
        self.model.set_threshold(self.threshold)  # filtra soltanto: nessun ricalcolo
        self._refresh_placeholder()

    # -- azioni sui risultati ---------------------------------------------------------------
    def _selected_matches(self):
        rows = self.view.selected_rows()
        if not rows and self.view.currentIndex().isValid():
            rows = [self.view.currentIndex().row()]
        return [self.model.match_at(r) for r in rows if r < self.model.rowCount()]

    def reveal_selected(self) -> None:
        sel = self._selected_matches()
        if sel:
            reveal_in_finder(sel[0].path)

    def open_viewer(self, row: int) -> None:
        visible = self.model.visible()
        if not (0 <= row < len(visible)):
            return
        if self.viewer is None:
            self.viewer = PhotoViewer(self.thumbs, self)
        self.viewer.set_matches(visible, row)
        self.viewer.show()
        self.viewer.raise_()
        self.viewer.activateWindow()

    def _grid_menu(self, pos) -> None:
        idx = self.view.indexAt(pos)
        if not idx.isValid():
            return
        menu = QMenu(self)
        menu.addAction("Apri", lambda: self.open_viewer(idx.row()))
        menu.addAction("Mostra nel Finder", lambda: reveal_in_finder(self.model.match_at(idx.row()).path))
        menu.addSeparator()
        menu.addAction("Esporta le foto trovate…", self.export_results)
        menu.exec(self.view.viewport().mapToGlobal(pos))

    def export_results(self) -> None:
        matches = self.model.visible()
        if not matches:
            return
        start = self.settings.value("last_export_dir", os.path.expanduser("~/Desktop"))
        dest = QFileDialog.getExistingDirectory(
            self, f"Dove copiare le {len(matches)} foto trovate?", start)
        if not dest:
            return
        dest = os.path.abspath(dest)
        if self.root and (dest == self.root or dest.startswith(os.path.join(self.root, ""))):
            answer = QMessageBox.question(
                self, APP_NAME,
                "La cartella scelta è dentro l'album: le copie verrebbero analizzate di nuovo "
                "alla prossima ricerca e comparirebbero due volte.\n\nCopiare lo stesso?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.settings.setValue("last_export_dir", dest)
        dialog = QProgressDialog("Copia delle foto in corso…", "Annulla", 0, len(matches), self)
        dialog.setWindowTitle("Esporta")
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(300)
        task = self.runner.start(
            run_export, [m.path for m in matches], dest,
            on_progress=lambda p: dialog.setValue(p[0]),
            on_done=lambda report: self._export_done(report, dest, dialog),
            on_failed=lambda msg: (dialog.close(), QMessageBox.critical(self, APP_NAME, f"Esportazione non riuscita.\n\n{msg}")))
        dialog.canceled.connect(task.cancel)

    def _export_done(self, report: ExportReport, dest: str, dialog: QProgressDialog) -> None:
        dialog.close()
        text = f"Copiate {fmt_count(len(report.copied), 'foto', 'foto')} in «{os.path.basename(dest) or dest}»."
        if report.cancelled:
            text = "Esportazione annullata. " + text
        if report.errors:
            text += "\n\nNon copiate:\n" + "\n".join(f"• {os.path.basename(s)}: {e}" for s, e in report.errors[:10])
        box = QMessageBox(QMessageBox.Icon.Information, APP_NAME, text, parent=self)
        show = box.addButton("Apri la cartella", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() is show:
            open_folder(dest)

    # -- foto illeggibili -------------------------------------------------------------------
    def show_errors(self) -> None:
        if not self.errors:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Foto non leggibili")
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel("Queste foto sono state saltate perché non si possono leggere.\n"
                             "Verranno riprovate se cambiano."))
        lst = QListWidget()
        lst.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        for path, why in self.errors:
            rel = os.path.relpath(path, self.root) if self.root else path
            lst.addItem(f"{rel} — {why}")
            lst.item(lst.count() - 1).setToolTip(path)
        lay.addWidget(lst)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        reveal = buttons.addButton("Mostra nel Finder", QDialogButtonBox.ButtonRole.ActionRole)
        reveal.clicked.connect(lambda: lst.currentRow() >= 0 and reveal_in_finder(self.errors[lst.currentRow()][0]))
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        dlg.resize(620, 360)
        dlg.exec()

    # -- cache ------------------------------------------------------------------------------
    def clear_cache(self) -> None:
        if self.index_task is not None:
            return
        with CacheStore() as store:
            files, _ = store.stats()
            size = store.disk_size()
        answer = QMessageBox.question(
            self, "Svuota cache",
            f"Cancellare le impronte e le miniature salvate di tutte le cartelle "
            f"({fmt_count(files, 'foto', 'foto')}, {fmt_bytes(size)})?\n\n"
            "Le foto originali non vengono toccate. La prossima ricerca dovrà rianalizzare le cartelle.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if answer != QMessageBox.StandardButton.Yes:
            return
        with CacheStore() as store:
            store.clear()
        self.thumbs.clear()
        self.model.clear()
        self.table = None
        self.errors = []
        self.root = None
        self.panel.set_folder(None)
        self.setWindowTitle(APP_NAME)
        self._refresh_placeholder()
        self.statusBar().showMessage("Cache svuotata.", 6000)

    def show_about(self) -> None:
        QMessageBox.about(
            self, f"Informazioni su {APP_NAME}",
            f"<h3>{APP_NAME} {APP_VERSION}</h3>"
            "<p>Trova una persona in un album di foto. Tutto avviene su questo Mac: "
            "nessuna foto e nessuna impronta esce dal computer.</p>"
            "<p>Riconoscimento: modelli InsightFace <i>buffalo_s</i> (SCRFD + ArcFace MobileFaceNet), "
            "rilasciati solo per uso non commerciale.</p>"
            f"<p>Cache: {data_dir()}</p>")

    # -- trascinamento -----------------------------------------------------------------------
    def dragEnterEvent(self, event) -> None:
        if self._dropped_path(event) is not None:
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        path = self._dropped_path(event)
        if path is None:
            return
        event.acceptProposedAction()
        if os.path.isdir(path):
            self.open_folder(path)
        else:
            self.open_reference(path)

    @staticmethod
    def _dropped_path(event) -> str | None:
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if len(urls) != 1 or not urls[0].isLocalFile():
            return None
        path = urls[0].toLocalFile()
        if os.path.isdir(path) or os.path.splitext(path)[1].lower() in SUPPORTED_EXTENSIONS:
            return path
        return None

    def closeEvent(self, event) -> None:
        self.settings.setValue("geometry", self.saveGeometry())
        if self.index_task is not None:
            self.index_task.cancel()
        self.runner.cancel_all()
        self.runner.wait(5000)
        self.thumbs.runner.wait(2000)
        if self.viewer is not None:
            self.viewer.close()
        super().closeEvent(event)
