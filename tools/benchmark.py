"""Misura la velocità dell'analisi: CPU contro CoreML, numero di thread.

Genera (una volta) un album sintetico di foto "da fotocamera" (4032x3024, JPEG e HEIC) a
partire dalle foto di prova, poi analizza l'album con varie configurazioni usando ogni volta
una cache vuota.

    .venv/bin/python tools/benchmark.py <cartella_album_sintetico> [--jpeg 160] [--heic 24]
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image  # noqa: E402

from trovavolti.core.imageio import load_image  # noqa: E402


def make_album(dest: Path, n_jpeg: int, n_heic: int) -> None:
    import pillow_heif
    pillow_heif.register_heif_opener()
    photos = sorted((ROOT / "tests/fixtures/photos").glob("*.jpg"))
    sources = [Image.open(p).convert("RGB") for p in photos]
    rng = random.Random(0)
    dest.mkdir(parents=True, exist_ok=True)
    for i in range(n_jpeg + n_heic):
        bg = rng.choice(sources).resize((4032, 3024), Image.Resampling.BILINEAR)
        for _ in range(rng.randint(0, 3)):
            face = rng.choice(sources)
            h = rng.randint(700, 1600)
            w = int(face.width * h / face.height)
            bg.paste(face.resize((w, h)), (rng.randint(0, 4032 - w), rng.randint(0, 3024 - h)))
        ext = "jpg" if i < n_jpeg else "heic"
        bg.save(dest / f"IMG_{i:04d}.{ext}", quality=90)
        print(f"\rgenerazione album: {i + 1}/{n_jpeg + n_heic}", end="", flush=True)
    print()


def stage_timings(album: Path, engine) -> None:
    files = sorted(album.iterdir())
    for ext in (".jpg", ".heic"):
        sample = [f for f in files if f.suffix == ext][:12]
        if not sample:
            continue
        t_dec = t_det = 0.0
        for f in sample:
            t0 = time.perf_counter()
            img = load_image(f)
            t1 = time.perf_counter()
            engine.analyze_image(img)
            t2 = time.perf_counter()
            t_dec += t1 - t0
            t_det += t2 - t1
        n = len(sample)
        print(f"  {ext:5s} lettura {t_dec / n * 1000:6.1f} ms/foto   riconoscimento {t_det / n * 1000:6.1f} ms/foto")


def run(album: Path, provider: str, workers: int, intra: int) -> float:
    from trovavolti.core.cache import CacheStore
    from trovavolti.core.engine import FaceEngine
    from trovavolti.core.indexer import Indexer
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["TROVAVOLTI_DATA_DIR"] = tmp
        t0 = time.perf_counter()
        engine = FaceEngine(provider=provider, intra_threads=intra)
        t_load = time.perf_counter() - t0
        with CacheStore() as store:
            t0 = time.perf_counter()
            result = Indexer(engine, store, workers=workers).index(album)
            elapsed = time.perf_counter() - t0
    n = len(result.entries)
    print(f"  {provider:6s} thread={workers:2d} intra={intra}  {n} foto in {elapsed:6.2f} s "
          f"= {n / elapsed:5.1f} foto/s  (caricamento modelli {t_load:.2f} s)")
    return elapsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("album", type=Path)
    ap.add_argument("--jpeg", type=int, default=160)
    ap.add_argument("--heic", type=int, default=24)
    args = ap.parse_args()
    if not args.album.exists() or not any(args.album.iterdir()):
        make_album(args.album, args.jpeg, args.heic)

    from trovavolti.core.engine import FaceEngine
    print(f"CPU: {os.cpu_count()} core logici")
    for provider in ("cpu", "coreml"):
        print(f"tempi per fase, un solo thread ({provider}):")
        stage_timings(args.album, FaceEngine(provider=provider))
    print("analisi completa dell'album:")
    for workers in (1, 2, 4, 6, 8, 10, 12):
        run(args.album, "cpu", workers, 1)
    run(args.album, "cpu", 1, 8)
    for workers in (1, 4, 8):
        run(args.album, "coreml", workers, 1)


if __name__ == "__main__":
    main()
