"""Fixture comuni: motore, album di prova generato da foto di pubblico dominio, cache isolata."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PHOTOS = ROOT / "tests" / "fixtures" / "photos"

# Foto in cui compare la persona A (Joe Biden) con un volto riconoscibile.
BIDEN_PHOTOS = {"biden_2013.jpg", "obama_biden_2015_feb.jpg"}
# Foto in cui compare la persona B (Barack Obama).
OBAMA_PHOTOS = {"obama_biden_2009.jpg", "obama_biden_2015.jpg", "obama_biden_2015_feb.jpg"}
OTHER_PEOPLE = {"harris_2021.jpg", "michelle_obama_2013.jpg", "bush_2003.jpg",
                "pence_2017.jpg", "powell_2001.jpg", "kerry_2013.jpg"}

# Come Pillow applica l'orientamento EXIF, e l'operazione inversa per costruire le foto di prova.
INVERSE_ORIENTATION = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path_factory, monkeypatch):
    """Ogni test usa una propria cartella dati, mai quella vera dell'utente."""
    data = tmp_path_factory.mktemp("appdata")
    monkeypatch.setenv("TROVAVOLTI_DATA_DIR", str(data))
    return data


@pytest.fixture(scope="session")
def engine():
    from trovavolti.core.engine import FaceEngine
    return FaceEngine()


@pytest.fixture(scope="session")
def ref_biden():
    return PHOTOS / "ref_biden_2021.jpg"


@pytest.fixture(scope="session")
def ref_obama():
    return PHOTOS / "ref_obama_2012.jpg"


def save_with_orientation(upright: Image.Image, orientation: int, dest: Path, **kw) -> None:
    """Salva ``upright`` come la scatterebbe una fotocamera con il tag EXIF ``orientation``."""
    stored = upright.transpose(INVERSE_ORIENTATION[orientation]) if orientation != 1 else upright
    exif = Image.Exif()
    exif[0x0112] = orientation
    stored.save(dest, exif=exif, **kw)


def build_album(dest: Path) -> dict[str, str]:
    """Crea un album di prova in ``dest``. Restituisce {percorso: nome della foto di origine}."""
    import pillow_heif  # noqa: F401  (registra HEIC per il salvataggio)
    pillow_heif.register_heif_opener()

    origin: dict[str, str] = {}
    (dest / "2013" / "ritratti").mkdir(parents=True)
    (dest / "casa").mkdir()
    (dest / ".nascosta").mkdir()

    def put(rel: str, source: str, writer) -> None:
        path = dest / rel
        writer(path)
        origin[str(path)] = source

    for name in sorted(p.name for p in PHOTOS.glob("*.jpg")):
        if name.startswith("ref_"):
            continue
        sub = "2013" if name.endswith("2013.jpg") else "casa"
        src = PHOTOS / name
        put(f"{sub}/{name}", name, lambda p, s=src: p.write_bytes(s.read_bytes()))

    biden = Image.open(PHOTOS / "biden_2013.jpg").convert("RGB")
    put("2013/ritratti/biden.png", "biden_2013.jpg", lambda p: biden.save(p))
    put("2013/ritratti/biden.webp", "biden_2013.jpg", lambda p: biden.save(p, quality=90))
    put("2013/ritratti/biden.HEIC", "biden_2013.jpg", lambda p: biden.save(p, quality=90))
    put("2013/ritratti/biden_ruotata.jpg", "biden_2013.jpg",
        lambda p: save_with_orientation(biden, 6, p, quality=92))
    # Foto grande (riduzione prima del rilevamento)
    big = biden.resize((biden.width * 4, biden.height * 4), Image.Resampling.BICUBIC)
    put("2013/ritratti/biden_grande.jpeg", "biden_2013.jpg", lambda p: big.save(p, quality=90))

    # Foto senza volti
    rng = np.random.default_rng(0)
    noise = Image.fromarray(rng.integers(0, 255, (600, 800, 3), dtype=np.uint8))
    put("casa/paesaggio.jpg", "", lambda p: noise.save(p, quality=85))

    # Foto illeggibili: devono essere saltate e segnalate
    put("casa/rotta.jpg", "", lambda p: p.write_bytes(b"questo non e' un jpeg" * 50))
    truncated = (PHOTOS / "powell_2001.jpg").read_bytes()
    put("casa/troncata.jpg", "", lambda p: p.write_bytes(truncated[: len(truncated) // 3]))

    # Da ignorare: file nascosti, cartelle nascoste, formati non supportati
    (dest / ".nascosta" / "segreta.jpg").write_bytes((PHOTOS / "biden_2013.jpg").read_bytes())
    (dest / "casa" / "._biden.jpg").write_bytes(b"AppleDouble")
    (dest / "casa" / "note.txt").write_text("non una foto")
    return origin


@pytest.fixture
def album(tmp_path) -> tuple[Path, dict[str, str]]:
    root = tmp_path / "Album di prova"
    root.mkdir()
    return root, build_album(root)


def snapshot(root: Path) -> dict[str, tuple[str, int, int]]:
    """Impronta di tutti i file di una cartella (contenuto, data di modifica, permessi)."""
    out = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            p = os.path.join(dirpath, f)
            st = os.stat(p)
            out[p] = (hashlib.sha256(Path(p).read_bytes()).hexdigest(), st.st_mtime_ns, st.st_mode)
    return out
