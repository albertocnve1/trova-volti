"""Esportazione: copie fedeli, nessuna sovrascrittura, originali intatti."""

from __future__ import annotations

import os
from pathlib import Path

from conftest import snapshot
from trovavolti.core.export import export_photos


def _make(path: Path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    os.utime(path, (1_600_000_000, 1_600_000_000))
    return str(path)


def test_copies_preserve_content_and_dates(tmp_path):
    src = _make(tmp_path / "album" / "a.jpg", b"AAA")
    dest = tmp_path / "out"
    report = export_photos([src], dest)
    assert report.copied == [(src, str(dest / "a.jpg"))]
    assert (dest / "a.jpg").read_bytes() == b"AAA"
    assert int((dest / "a.jpg").stat().st_mtime) == 1_600_000_000


def test_never_overwrites_and_resolves_name_clashes(tmp_path):
    album = tmp_path / "album"
    a1 = _make(album / "2019" / "foto.jpg", b"uno")
    a2 = _make(album / "2020" / "foto.jpg", b"due")
    dest = tmp_path / "out"
    _make(dest / "foto.jpg", b"gia' presente")
    report = export_photos([a1, a2, a1], dest)  # a1 due volte: copiata una sola volta
    assert (dest / "foto.jpg").read_bytes() == b"gia' presente"
    assert (dest / "foto (2).jpg").read_bytes() == b"uno"
    assert (dest / "foto (3).jpg").read_bytes() == b"due"
    assert len(report.copied) == 2 and not report.errors


def test_originals_untouched(tmp_path):
    album = tmp_path / "album"
    files = [_make(album / f"{i}.jpg", bytes([i]) * 1000) for i in range(5)]
    before = snapshot(album)
    export_photos(files, tmp_path / "out")
    export_photos(files, tmp_path / "out")
    assert snapshot(album) == before
    assert len(os.listdir(tmp_path / "out")) == 10


def test_missing_source_is_reported_without_side_effects(tmp_path):
    ok = _make(tmp_path / "album" / "ok.jpg", b"ok")
    dest = tmp_path / "out"
    _make(dest / "sparita.jpg", b"file dell'utente")
    report = export_photos([str(tmp_path / "album" / "sparita.jpg"), ok], dest)
    assert [os.path.basename(s) for s, _ in report.errors] == ["sparita.jpg"]
    assert (dest / "sparita.jpg").read_bytes() == b"file dell'utente"  # non toccato
    assert sorted(os.listdir(dest)) == ["ok.jpg", "sparita.jpg"]


def test_cancel(tmp_path):
    files = [_make(tmp_path / "album" / f"{i}.jpg", b"x") for i in range(10)]
    calls = []
    report = export_photos(files, tmp_path / "out", on_progress=lambda d, t: calls.append(d),
                           should_stop=lambda: len(calls) >= 4)
    assert report.cancelled and len(report.copied) == 4
