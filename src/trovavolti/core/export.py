"""Esportazione: copia le foto trovate in una cartella scelta dall'utente.

Gli originali vengono solo letti. Nella destinazione non si sovrascrive mai nulla:
se un nome è già usato si aggiunge un numero, es. ``foto (2).jpg``.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable


@dataclass
class ExportReport:
    copied: list[tuple[str, str]] = field(default_factory=list)  # (origine, destinazione)
    errors: list[tuple[str, str]] = field(default_factory=list)  # (origine, motivo)
    cancelled: bool = False


def _exclusive_copy(src: str, dest_dir: Path) -> Path:
    """Copia ``src`` in ``dest_dir`` con un nome libero; la creazione esclusiva ('x')
    garantisce che nessun file esistente venga sovrascritto."""
    stem, ext = os.path.splitext(os.path.basename(src))
    with open(src, "rb") as fsrc:
        n = 1
        while True:
            name = f"{stem}{ext}" if n == 1 else f"{stem} ({n}){ext}"
            dst = dest_dir / name
            try:
                fdst = open(dst, "xb")
            except FileExistsError:
                n += 1
                continue
            try:
                with fdst:
                    shutil.copyfileobj(fsrc, fdst, 1 << 20)
            except BaseException:
                dst.unlink(missing_ok=True)  # copia incompleta: era un file creato da noi
                raise
            break
    shutil.copystat(src, dst)  # mantiene le date dell'originale
    return dst


def export_photos(paths: Iterable[str], dest_dir: str | Path,
                  on_progress: Callable[[int, int], None] | None = None,
                  should_stop: Callable[[], bool] | None = None) -> ExportReport:
    paths = list(dict.fromkeys(paths))  # senza doppioni, ordine invariato
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    report = ExportReport()
    for i, src in enumerate(paths):
        if should_stop and should_stop():
            report.cancelled = True
            break
        try:
            dst = _exclusive_copy(src, dest)
            report.copied.append((src, str(dst)))
        except OSError as exc:
            report.errors.append((src, exc.strerror or str(exc)))
        if on_progress:
            on_progress(i + 1, len(paths))
    return report
