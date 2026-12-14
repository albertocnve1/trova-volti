"""Cache locale delle analisi (SQLite) in ~/Library/Application Support/Trova Volti/.

Per ogni foto: percorso, dimensione e data di modifica (la chiave), dimensioni della foto,
esito dell'analisi, miniatura e volti trovati (riquadro normalizzato + impronta a 512 numeri).
Una foto con dimensione o data di modifica diverse da quelle salvate viene rianalizzata.

Ogni thread deve usare la propria istanza di ``CacheStore`` (una connessione SQLite ciascuna).
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from ..config import PIPELINE_VERSION, cache_db_path
from .embedder import EMBEDDING_SIZE
from .engine import Face
from .scanner import FileEntry

STATUS_OK = 0
STATUS_ERROR = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    status INTEGER NOT NULL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    det_score REAL NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS faces_by_file ON faces(file_id);
CREATE TABLE IF NOT EXISTS thumbs (
    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    data BLOB NOT NULL
);
"""


@dataclass
class FileAnalysis:
    """Risultato dell'analisi di una foto, pronto da salvare in cache."""
    entry: FileEntry
    width: int = 0
    height: int = 0
    faces: list[Face] = field(default_factory=list)
    thumbnail: bytes | None = None
    error: str | None = None


@dataclass
class FaceTable:
    """Tutti i volti delle foto di una cartella, in forma di matrici (per la ricerca)."""
    paths: list[str]
    widths: np.ndarray  # (P,) per foto
    heights: np.ndarray
    face_photo: np.ndarray  # (F,) indice in ``paths``
    bboxes: np.ndarray  # (F, 4) normalizzati
    embeddings: np.ndarray  # (F, 512) float32, lunghezza 1

    @property
    def photo_count(self) -> int:
        return len(self.paths)

    @property
    def face_count(self) -> int:
        return len(self.face_photo)


def _prefix_bounds(root: str) -> tuple[str, str]:
    """Intervallo di stringhe che contiene tutti i percorsi sotto ``root``."""
    prefix = os.path.join(os.path.abspath(root), "")
    return prefix, prefix[:-1] + chr(ord(prefix[-1]) + 1)


class CacheStore:
    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else cache_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, timeout=30)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._ensure_schema()

    # -- schema ---------------------------------------------------------------------------
    def _ensure_schema(self) -> None:
        with self.conn:
            self.conn.executescript(_SCHEMA)
            row = self.conn.execute("SELECT value FROM meta WHERE key='pipeline_version'").fetchone()
            if row is None or row[0] != str(PIPELINE_VERSION):
                # Modello o pre-elaborazione cambiati: le impronte salvate non sono più confrontabili.
                self.conn.execute("DELETE FROM files")
                self.conn.execute("INSERT OR REPLACE INTO meta VALUES ('pipeline_version', ?)",
                                  (str(PIPELINE_VERSION),))

    def close(self) -> None:
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- lettura ---------------------------------------------------------------------------
    def signatures_under(self, root: str | Path) -> dict[str, tuple[int, int]]:
        lo, hi = _prefix_bounds(os.fspath(root))
        rows = self.conn.execute(
            "SELECT path, size, mtime_ns FROM files WHERE path >= ? AND path < ?", (lo, hi))
        return {p: (s, m) for p, s, m in rows}

    def errors_under(self, root: str | Path) -> list[tuple[str, str]]:
        lo, hi = _prefix_bounds(os.fspath(root))
        rows = self.conn.execute(
            "SELECT path, error FROM files WHERE path >= ? AND path < ? AND status = ? ORDER BY path",
            (lo, hi, STATUS_ERROR))
        return [(p, e or "errore sconosciuto") for p, e in rows]

    def load_faces(self, root: str | Path, only_paths: Iterable[str] | None = None) -> FaceTable:
        lo, hi = _prefix_bounds(os.fspath(root))
        allowed = set(only_paths) if only_paths is not None else None
        rows = self.conn.execute(
            """SELECT f.path, f.width, f.height, fa.x1, fa.y1, fa.x2, fa.y2, fa.embedding
               FROM faces fa JOIN files f ON f.id = fa.file_id
               WHERE f.path >= ? AND f.path < ? AND f.status = ?
               ORDER BY f.path, fa.id""", (lo, hi, STATUS_OK))
        paths: list[str] = []
        widths: list[int] = []
        heights: list[int] = []
        index: dict[str, int] = {}
        face_photo: list[int] = []
        bboxes: list[tuple[float, float, float, float]] = []
        blobs: list[bytes] = []
        for path, w, h, x1, y1, x2, y2, emb in rows:
            if allowed is not None and path not in allowed:
                continue
            i = index.get(path)
            if i is None:
                i = index[path] = len(paths)
                paths.append(path)
                widths.append(w)
                heights.append(h)
            face_photo.append(i)
            bboxes.append((x1, y1, x2, y2))
            blobs.append(emb)
        if blobs:
            embeddings = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(-1, EMBEDDING_SIZE)
        else:
            embeddings = np.zeros((0, EMBEDDING_SIZE), dtype=np.float32)
        return FaceTable(
            paths=paths,
            widths=np.array(widths, dtype=np.int64),
            heights=np.array(heights, dtype=np.int64),
            face_photo=np.array(face_photo, dtype=np.int64),
            bboxes=np.array(bboxes, dtype=np.float32).reshape(-1, 4),
            embeddings=embeddings,
        )

    def thumbnail(self, path: str) -> bytes | None:
        row = self.conn.execute(
            "SELECT t.data FROM thumbs t JOIN files f ON f.id = t.file_id WHERE f.path = ?",
            (path,)).fetchone()
        return row[0] if row else None

    def stats(self) -> tuple[int, int]:
        files = self.conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
        faces = self.conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        return files, faces

    def disk_size(self) -> int:
        total = 0
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(self.db_path) + suffix)
            if p.exists():
                total += p.stat().st_size
        return total

    # -- scrittura -------------------------------------------------------------------------
    def put(self, result: FileAnalysis) -> None:
        """Salva (o sostituisce) l'analisi di una foto. Chiamare ``commit`` dopo un gruppo."""
        e = result.entry
        cur = self.conn.cursor()
        cur.execute("DELETE FROM files WHERE path = ?", (e.path,))  # elimina anche volti e miniatura
        status = STATUS_ERROR if result.error else STATUS_OK
        cur.execute(
            "INSERT INTO files (path, size, mtime_ns, width, height, status, error) VALUES (?,?,?,?,?,?,?)",
            (e.path, e.size, e.mtime_ns, result.width, result.height, status, result.error))
        file_id = cur.lastrowid
        if result.faces:
            cur.executemany(
                "INSERT INTO faces (file_id, x1, y1, x2, y2, det_score, embedding) VALUES (?,?,?,?,?,?,?)",
                [(file_id, *f.bbox, f.score, np.asarray(f.embedding, dtype=np.float32).tobytes())
                 for f in result.faces])
        if result.thumbnail:
            cur.execute("INSERT INTO thumbs (file_id, data) VALUES (?, ?)", (file_id, result.thumbnail))

    def commit(self) -> None:
        self.conn.commit()

    def remove_missing(self, root: str | Path, present: set[str]) -> int:
        """Toglie dalla cache le foto sotto ``root`` che non esistono più."""
        gone = [p for p in self.signatures_under(root) if p not in present]
        if gone:
            with self.conn:
                self.conn.executemany("DELETE FROM files WHERE path = ?", [(p,) for p in gone])
        return len(gone)

    def clear(self) -> None:
        """Svuota completamente la cache (impronte e miniature)."""
        with self.conn:
            self.conn.execute("DELETE FROM files")
        self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.conn.execute("VACUUM")
