"""Avvio dell'applicazione Qt."""

from __future__ import annotations

import logging
import os
import sys

from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from ..config import APP_NAME, APP_VERSION, resource_dir


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    _setup_logging()
    QCoreApplication.setOrganizationName(APP_NAME)
    QCoreApplication.setOrganizationDomain("trovavolti.local")
    QCoreApplication.setApplicationName(APP_NAME)
    QCoreApplication.setApplicationVersion(APP_VERSION)
    app = QApplication(argv)
    app.setApplicationDisplayName(APP_NAME)
    icon = resource_dir() / "assets" / "AppIcon.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))

    from .main_window import MainWindow

    window = MainWindow(provider=os.environ.get("TROVAVOLTI_PROVIDER", "cpu"))
    window.show()
    window.raise_()
    return app.exec()


def _setup_logging() -> None:
    """Registro locale in ~/Library/Logs/Trova Volti/ (solo errori e avvisi, mai inviato altrove)."""
    from logging.handlers import RotatingFileHandler
    from pathlib import Path

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        log_dir = Path.home() / "Library" / "Logs" / APP_NAME
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(log_dir / "trovavolti.log", maxBytes=1_000_000, backupCount=2))
    except OSError:
        pass
    logging.basicConfig(level=logging.WARNING, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
