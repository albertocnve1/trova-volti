"""Prova dell'interfaccia senza finestra visibile (piattaforma Qt "offscreen")."""

from __future__ import annotations

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from conftest import BIDEN_PHOTOS  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def wait_until(app, condition, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def window(qapp, monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    QSettings.setPath(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, str(tmp_path))
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path))
    from trovavolti.ui.main_window import MainWindow
    w = MainWindow()
    w.show()
    yield w
    w.close()


def test_folder_then_reference_then_results(qapp, window, album, ref_biden, tmp_path):
    root, origin = album
    window.open_folder(str(root))
    assert wait_until(qapp, lambda: window.table is not None), "analisi non terminata"
    assert window.panel.errors_button.isVisible() or not window.isVisible()
    window.open_reference(str(ref_biden))
    assert wait_until(qapp, lambda: window.ref_embedding is not None), "riferimento non elaborato"
    found = {origin[m.path] for m in window.model.visible()}
    assert found == BIDEN_PHOTOS
    assert window.stack.currentWidget() is window.view
    # le miniature arrivano dalla cache
    for m in window.model.visible():
        window.thumbs.get(m.path)
    assert wait_until(qapp, lambda: all(window.thumbs._cache.get(m.path) for m in window.model.visible()))
    qapp.processEvents()
    out = os.environ.get("TROVAVOLTI_SCREENSHOT")
    if out:
        window.grab().save(out)


def test_slider_viewer_export_and_clear(qapp, window, album, ref_biden, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    root, origin = album
    window.open_folder(str(root))
    window.open_reference(str(ref_biden))
    assert wait_until(qapp, lambda: window.table is not None and window.ref_embedding is not None)
    n_default = window.model.rowCount()
    total = window.model.total()

    # slider: tutto a destra = soglia minima = più risultati; a sinistra = meno
    window.slider.setValue(window.slider.minimum())
    assert window.model.rowCount() >= n_default
    window.slider.setValue(window.slider.maximum())
    assert window.model.rowCount() <= n_default
    window.slider.setValue(38)
    assert window.model.rowCount() == n_default
    assert window.model.total() == total  # nessun ricalcolo: stessa lista

    # visore
    window.open_viewer(0)
    assert wait_until(qapp, lambda: window.viewer.matches[0].path in window.viewer._cache)
    window.viewer.go(1)
    out = os.environ.get("TROVAVOLTI_SCREENSHOT")
    if out:
        qapp.processEvents()
        window.viewer.grab().save(out.replace(".png", "_viewer.png"))
    window.viewer.close()

    # esportazione (dialoghi simulati)
    dest = tmp_path / "esportate"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(dest))
    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
    window.export_results()
    assert wait_until(qapp, lambda: dest.exists() and len(os.listdir(dest)) == n_default)

    # svuota cache
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    window.clear_cache()
    from trovavolti.core.cache import CacheStore
    with CacheStore() as store:
        assert store.stats() == (0, 0)
    assert window.model.rowCount() == 0
