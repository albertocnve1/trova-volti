"""Scansione ricorsiva di una cartella di foto."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ..config import SUPPORTED_EXTENSIONS


@dataclass(frozen=True)
class FileEntry:
    path: str  # percorso assoluto
    size: int
    mtime_ns: int

    @property
    def signature(self) -> tuple[int, int]:
        return (self.size, self.mtime_ns)


def scan_folder(root: str | Path, should_stop=None) -> list[FileEntry]:
    """Tutte le foto supportate in ``root`` e nelle sottocartelle, in ordine di percorso.

    Salta file e cartelle nascosti (es. ``.DS_Store``, ``._foto.jpg``) e non segue i
    collegamenti simbolici alle cartelle (evita cicli).
    """
    root = os.path.abspath(os.fspath(root))
    entries: list[FileEntry] = []
    stack = [root]
    while stack:
        if should_stop is not None and should_stop():
            break
        current = stack.pop()
        try:
            it = os.scandir(current)
        except OSError:
            continue
        with it:
            for de in it:
                name = de.name
                if name.startswith("."):
                    continue
                try:
                    if de.is_dir(follow_symlinks=False):
                        stack.append(de.path)
                    elif de.is_file() and os.path.splitext(name)[1].lower() in SUPPORTED_EXTENSIONS:
                        st = de.stat()
                        entries.append(FileEntry(de.path, st.st_size, st.st_mtime_ns))
                except OSError:
                    continue
    entries.sort(key=lambda e: e.path)
    return entries
