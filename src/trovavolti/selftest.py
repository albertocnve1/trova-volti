"""Verifica da riga di comando, utile sulla .app impacchettata (modelli, onnxruntime, HEIC):

    "Trova Volti.app/Contents/MacOS/Trova Volti" --self-test <cartella> <foto_riferimento> [soglia]

Usa una cache temporanea (non tocca quella dell'utente) e stampa le foto trovate.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time


def main(args: list[str]) -> int:
    if len(args) < 2:
        print(__doc__)
        return 2
    folder, ref = args[0], args[1]
    threshold = float(args[2]) if len(args) > 2 else None
    tmp = tempfile.TemporaryDirectory(prefix="trovavolti-selftest-")
    os.environ["TROVAVOLTI_DATA_DIR"] = tmp.name

    from .config import DEFAULT_THRESHOLD, models_dir
    from .core.cache import CacheStore
    from .core.engine import FaceEngine
    from .core.indexer import Indexer
    from .core.search import filter_by_threshold, search

    threshold = DEFAULT_THRESHOLD if threshold is None else threshold
    print(f"modelli: {models_dir()}")
    engine = FaceEngine()
    _, faces = engine.analyze_file(ref)
    if not faces:
        print("nessun volto nella foto di riferimento")
        return 1
    faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    with CacheStore() as store:
        indexer = Indexer(engine, store)
        t0 = time.monotonic()
        first = indexer.index(folder)
        t1 = time.monotonic()
        second = indexer.index(folder)
        t2 = time.monotonic()
        table = store.load_faces(folder, [e.path for e in second.entries])
    found = filter_by_threshold(search(table, faces[0].embedding), threshold)
    print(f"foto: {len(first.entries)}, volti: {table.face_count}, illeggibili: {len(first.errors)}")
    print(f"prima analisi: {t1 - t0:.2f} s ({first.analyzed} analizzate), seconda: {t2 - t1:.2f} s "
          f"({second.cached} dalla cache)")
    print(f"trovate con soglia {threshold:.2f}: {len(found)}")
    for m in found:
        print(f"  {m.score:.3f}  {m.path}")
    for path, why in first.errors:
        print(f"  illeggibile: {path} ({why})")
    tmp.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
