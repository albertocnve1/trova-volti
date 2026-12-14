"""Percorso completo senza interfaccia: cartella → riferimento → risultati, offline."""

from __future__ import annotations

import os
import socket
import time

import pytest

from conftest import BIDEN_PHOTOS, OBAMA_PHOTOS, snapshot
from trovavolti.config import DEFAULT_THRESHOLD
from trovavolti.core.cache import CacheStore
from trovavolti.core.engine import FaceEngine
from trovavolti.core.export import export_photos
from trovavolti.core.indexer import Indexer
from trovavolti.core.search import filter_by_threshold, search


@pytest.fixture
def no_network(monkeypatch):
    """Qualsiasi tentativo di connessione fa fallire il test."""
    def refuse(*args, **kwargs):
        raise AssertionError(f"tentativo di connessione di rete: {args}")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def _reference(engine, path):
    _, faces = engine.analyze_file(path)
    assert len(faces) == 1
    return faces[0].embedding


def test_find_person_in_album(no_network, album, ref_biden, ref_obama, tmp_path):
    root, origin = album
    before = snapshot(root)
    engine = FaceEngine()  # creato con la rete bloccata: nessun download
    store = CacheStore()
    indexer = Indexer(engine, store)

    result = indexer.index(root)
    assert not result.cancelled

    # Persona A
    matches = search(store.load_faces(root, [e.path for e in result.entries]),
                     _reference(engine, ref_biden))
    found = filter_by_threshold(matches, DEFAULT_THRESHOLD)
    found_sources = {origin[m.path] for m in found}
    assert found_sources == BIDEN_PHOTOS
    # tutte le varianti della stessa foto (PNG, WEBP, HEIC, ruotata, grande) sono trovate
    variants = {p for p, s in origin.items() if s == "biden_2013.jpg"}
    assert variants <= {m.path for m in found}
    assert [m.score for m in found] == sorted((m.score for m in found), reverse=True)
    assert found[0].score > 0.6
    # il riquadro della variante ruotata è nella stessa posizione di quello della foto dritta
    by_path = {m.path: m for m in found}
    upright = by_path[str(root / "2013" / "biden_2013.jpg")]
    rotated = by_path[str(root / "2013" / "ritratti" / "biden_ruotata.jpg")]
    assert all(abs(a - b) < 0.01 for a, b in zip(upright.bbox, rotated.bbox))
    assert (rotated.width, rotated.height) == (upright.width, upright.height)

    # Persona B: seconda ricerca nella stessa cartella, tutto dalla cache
    t0 = time.monotonic()
    again = indexer.index(root)
    matches_b = search(store.load_faces(root, [e.path for e in again.entries]),
                       _reference(engine, ref_obama))
    elapsed = time.monotonic() - t0
    assert again.analyzed == 0
    assert elapsed < 1.0, f"la seconda ricerca dovrebbe essere quasi istantanea ({elapsed:.2f}s)"
    assert {origin[m.path] for m in filter_by_threshold(matches_b, DEFAULT_THRESHOLD)} == OBAMA_PHOTOS

    # Esportazione
    out = tmp_path / "esportate"
    report = export_photos([m.path for m in found], out)
    assert len(report.copied) == len(found) and not report.errors
    assert len(os.listdir(out)) == len(found)

    # Gli originali non sono stati né modificati né spostati
    assert snapshot(root) == before
    store.close()
