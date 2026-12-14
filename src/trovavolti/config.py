"""Costanti e percorsi dell'applicazione."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "Trova Volti"
APP_VERSION = "1.0.0"
BUNDLE_ID = "local.trovavolti"

# Formati accettati (estensione in minuscolo).
SUPPORTED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"})

# Ricerca
DEFAULT_THRESHOLD = 0.38
MIN_THRESHOLD = 0.15
MAX_THRESHOLD = 0.75

# Analisi
MAX_SIDE = 1600  # lato massimo dell'immagine di lavoro (le foto più grandi vengono ridotte)
THUMB_SIDE = 384  # lato massimo delle miniature salvate in cache
DET_SIZE = 640  # ingresso del rilevatore SCRFD (come InsightFace)
DET_THRESHOLD = 0.5  # punteggio minimo di un volto rilevato (come InsightFace)
NMS_THRESHOLD = 0.4

# Cambiare questo numero invalida la cache (nuovo modello o nuova pre-elaborazione).
PIPELINE_VERSION = 1


def resource_dir() -> Path:
    """Cartella delle risorse: dentro la .app se impacchettata, altrimenti la radice del progetto."""
    bundled = getattr(sys, "_MEIPASS", None)
    if bundled:
        return Path(bundled)
    return Path(__file__).resolve().parents[2]


def models_dir() -> Path:
    override = os.environ.get("TROVAVOLTI_MODELS_DIR")
    return Path(override) if override else resource_dir() / "models"


def data_dir() -> Path:
    """~/Library/Application Support/Trova Volti (sovrascrivibile per i test)."""
    override = os.environ.get("TROVAVOLTI_DATA_DIR")
    if override:
        return Path(override)
    return Path.home() / "Library" / "Application Support" / APP_NAME


def cache_db_path() -> Path:
    return data_dir() / "cache.sqlite3"
