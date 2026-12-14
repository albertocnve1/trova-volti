"""Analisi di una cartella: trova le foto nuove o modificate, le analizza in parallelo e
salva i risultati in cache. Avanzamento e annullamento tramite callback, nessuna dipendenza da Qt."""

from __future__ import annotations

import os
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .cache import CacheStore, FileAnalysis
from .engine import FaceEngine
from .imageio import ImageReadError, load_image, make_thumbnail
from .scanner import FileEntry, scan_folder


@dataclass
class Progress:
    done: int  # foto analizzate in questa sessione
    total: int  # foto da analizzare (nuove o modificate)
    cached: int  # foto già in cache, non rianalizzate
    errors: int
    elapsed: float  # secondi
    eta: float | None  # secondi stimati alla fine, None se non ancora stimabile


@dataclass
class IndexResult:
    root: str
    entries: list[FileEntry]
    analyzed: int
    cached: int
    removed: int
    errors: list[tuple[str, str]] = field(default_factory=list)  # (percorso, motivo)
    cancelled: bool = False
    elapsed: float = 0.0


def default_workers() -> int:
    # Misurato su M5 Pro (15 core): la velocità cresce fino a ~12 thread (tools/benchmark.py).
    return max(1, min(12, (os.cpu_count() or 4) - 2))


def analyze_entry(engine: FaceEngine, entry: FileEntry) -> FileAnalysis:
    """Analizza una foto. Non solleva eccezioni: un errore finisce in ``FileAnalysis.error``."""
    try:
        img = load_image(entry.path)
        faces = engine.analyze_image(img)
        thumb = make_thumbnail(img.image)
        return FileAnalysis(entry, img.width, img.height, faces, thumb)
    except ImageReadError as exc:
        return FileAnalysis(entry, error=str(exc))
    except MemoryError:
        return FileAnalysis(entry, error="foto troppo grande")
    except Exception as exc:  # un file anomalo non deve fermare l'analisi
        return FileAnalysis(entry, error=f"errore di analisi: {exc}")


class Indexer:
    def __init__(self, engine: FaceEngine, store: CacheStore, workers: int | None = None):
        self.engine = engine
        self.store = store
        self.workers = workers or default_workers()

    def index(self, root: str | Path,
              on_progress: Callable[[Progress], None] | None = None,
              should_stop: Callable[[], bool] | None = None) -> IndexResult:
        stop = should_stop or (lambda: False)
        root = os.path.abspath(os.fspath(root))
        start = time.monotonic()

        entries = scan_folder(root, stop)
        known = self.store.signatures_under(root)
        todo = [e for e in entries if known.get(e.path) != e.signature]
        cached = len(entries) - len(todo)
        removed = 0 if stop() else self.store.remove_missing(root, {e.path for e in entries})

        done = errors = 0
        cancelled = stop()
        last_commit = last_report = time.monotonic()

        def report(force: bool = False) -> None:
            nonlocal last_report
            now = time.monotonic()
            if on_progress is None or (not force and now - last_report < 0.1):
                return
            last_report = now
            elapsed = now - start
            eta = None
            if done >= 3 and elapsed > 0.5:
                eta = (len(todo) - done) * elapsed / done
            on_progress(Progress(done, len(todo), cached, errors, elapsed, eta))

        report(force=True)
        if todo and not cancelled:
            with ThreadPoolExecutor(self.workers, thread_name_prefix="analisi") as pool:
                pending = iter(todo)
                inflight: set[Future] = set()

                def submit_next() -> None:
                    entry = next(pending, None)
                    if entry is not None:
                        inflight.add(pool.submit(analyze_entry, self.engine, entry))

                for _ in range(self.workers * 2):
                    submit_next()
                while inflight:
                    finished, _ = wait(inflight, timeout=0.2, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        inflight.discard(fut)
                        result = fut.result()
                        self.store.put(result)
                        done += 1
                        errors += result.error is not None
                        if not cancelled:
                            submit_next()
                    if not cancelled and stop():
                        cancelled = True  # le foto già in lavorazione finiscono e vengono salvate
                    if time.monotonic() - last_commit > 1.0:
                        self.store.commit()
                        last_commit = time.monotonic()
                    report()
            self.store.commit()
        report(force=True)

        return IndexResult(
            root=root, entries=entries, analyzed=done, cached=cached, removed=removed,
            errors=self.store.errors_under(root), cancelled=cancelled,
            elapsed=time.monotonic() - start)
