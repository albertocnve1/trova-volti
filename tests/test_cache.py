"""Cache e analisi incrementale: chiave (percorso, dimensione, data di modifica)."""

from __future__ import annotations

import os
import shutil
import sqlite3

import numpy as np
import pytest

from conftest import PHOTOS
from trovavolti import config
from trovavolti.core.cache import CacheStore, FileAnalysis
from trovavolti.core.engine import Face
from trovavolti.core.indexer import Indexer
from trovavolti.core.scanner import FileEntry, scan_folder


class CountingEngine:
    """Avvolge il motore vero e conta le foto analizzate."""

    def __init__(self, engine):
        self.engine = engine
        self.calls = 0

    def analyze_image(self, img):
        self.calls += 1
        return self.engine.analyze_image(img)


@pytest.fixture
def store(isolated_data_dir):
    with CacheStore() as s:
        yield s


def test_cache_lives_in_data_dir(store, isolated_data_dir):
    assert store.db_path == isolated_data_dir / "cache.sqlite3"
    assert store.db_path.exists()


def test_default_data_dir_is_application_support(monkeypatch):
    monkeypatch.delenv("TROVAVOLTI_DATA_DIR")
    expected = os.path.expanduser("~/Library/Application Support/Trova Volti")
    assert str(config.data_dir()) == expected


def test_scan_finds_supported_files_only(album):
    root, origin = album
    found = {e.path for e in scan_folder(root)}
    assert found == set(origin)
    assert not any("/." in p for p in found)


def test_put_and_load_roundtrip(store, tmp_path):
    emb = np.random.default_rng(0).normal(size=512).astype(np.float32)
    emb /= np.linalg.norm(emb)
    entry = FileEntry(str(tmp_path / "a.jpg"), 123, 456)
    store.put(FileAnalysis(entry, 800, 600, [Face((0.1, 0.2, 0.3, 0.4), 0.9, emb)], b"thumb"))
    store.commit()
    table = store.load_faces(tmp_path)
    assert table.paths == [entry.path]
    assert table.widths.tolist() == [800] and table.heights.tolist() == [600]
    assert np.allclose(table.bboxes[0], (0.1, 0.2, 0.3, 0.4))
    assert np.array_equal(table.embeddings[0], emb)
    assert store.thumbnail(entry.path) == b"thumb"
    assert store.signatures_under(tmp_path) == {entry.path: (123, 456)}
    # Riscrivere la stessa foto sostituisce, non duplica
    store.put(FileAnalysis(entry, 800, 600, [], None))
    store.commit()
    assert store.load_faces(tmp_path).face_count == 0
    assert store.thumbnail(entry.path) is None


def test_prefix_does_not_leak_into_sibling_folders(store, tmp_path):
    for folder in ("Album", "Album 2", "Album/sub"):
        entry = FileEntry(str(tmp_path / folder / "x.jpg"), 1, 1)
        store.put(FileAnalysis(entry, 10, 10, [], None))
    store.commit()
    assert set(store.signatures_under(tmp_path / "Album")) == {
        str(tmp_path / "Album" / "x.jpg"), str(tmp_path / "Album" / "sub" / "x.jpg")}


def test_incremental_analysis(engine, store, album):
    root, origin = album
    counting = CountingEngine(engine)
    indexer = Indexer(counting, store, workers=4)

    first = indexer.index(root)
    assert first.analyzed == len(origin) and first.cached == 0
    assert {os.path.basename(p) for p, _ in first.errors} == {"rotta.jpg", "troncata.jpg"}
    readable = len(origin) - 2
    assert counting.calls == readable

    # Seconda analisi: tutto dalla cache, nessuna foto riletta
    second = indexer.index(root)
    assert second.analyzed == 0 and second.cached == len(origin)
    assert counting.calls == readable
    assert len(second.errors) == 2  # le foto illeggibili restano segnalate

    # Foto modificata (nuova data di modifica): solo quella viene rianalizzata
    changed = root / "2013" / "biden_2013.jpg"
    st = changed.stat()
    os.utime(changed, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    # Foto nuova
    shutil.copy(PHOTOS / "ref_obama_2012.jpg", root / "casa" / "nuova.jpg")
    # Foto cancellata
    (root / "casa" / "pence_2017.jpg").unlink()

    third = indexer.index(root)
    assert third.analyzed == 2
    assert third.removed == 1
    assert counting.calls == readable + 2
    paths = set(store.load_faces(root).paths)
    assert str(root / "casa" / "nuova.jpg") in paths
    assert str(root / "casa" / "pence_2017.jpg") not in paths

    # Stessa dimensione ma contenuto e data diversi: rianalizzata
    data = changed.read_bytes()
    changed.write_bytes(data)  # nuova data di modifica
    assert indexer.index(root).analyzed == 1


def test_cancel_keeps_partial_work(engine, store, album):
    root, origin = album
    indexer = Indexer(engine, store, workers=2)
    progress = []

    def stop():
        return len(progress) > 0 and progress[-1].done >= 3

    result = indexer.index(root, on_progress=progress.append, should_stop=stop)
    assert result.cancelled
    assert 3 <= result.analyzed < len(origin)
    # La volta successiva riprende da dove si era fermata
    resumed = indexer.index(root)
    assert resumed.cached == result.analyzed
    assert resumed.analyzed == len(origin) - result.analyzed


def test_progress_reports(engine, store, album):
    root, origin = album
    progress = []
    Indexer(engine, store, workers=3).index(root, on_progress=progress.append)
    assert progress[0].done == 0 and progress[0].total == len(origin)
    assert progress[-1].done == progress[-1].total == len(origin)
    assert progress[-1].errors == 2
    dones = [p.done for p in progress]
    assert dones == sorted(dones)


def test_pipeline_version_change_invalidates(store, tmp_path, monkeypatch):
    entry = FileEntry(str(tmp_path / "a.jpg"), 1, 1)
    store.put(FileAnalysis(entry, 10, 10, [], None))
    store.commit()
    store.close()
    monkeypatch.setattr("trovavolti.core.cache.PIPELINE_VERSION", config.PIPELINE_VERSION + 1)
    with CacheStore() as fresh:
        assert fresh.signatures_under(tmp_path) == {}


def test_clear(engine, store, album):
    root, _ = album
    Indexer(engine, store, workers=4).index(root)
    assert store.stats()[0] > 0
    other = CacheStore()  # un'altra connessione aperta (come quella dell'interfaccia)
    store.clear()
    assert store.stats() == (0, 0)
    assert other.signatures_under(root) == {}
    other.close()
    # il database resta valido
    con = sqlite3.connect(store.db_path)
    assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    con.close()
