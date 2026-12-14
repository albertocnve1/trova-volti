"""Lettura delle foto: formati, orientamento EXIF, riduzione, file illeggibili."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from conftest import PHOTOS, save_with_orientation
from trovavolti.core.imageio import ImageReadError, load_image, make_thumbnail


@pytest.fixture(scope="module")
def upright():
    return Image.open(PHOTOS / "biden_2013.jpg").convert("RGB")


def _single_face(engine, path):
    img = load_image(path)
    faces = engine.analyze_image(img)
    assert len(faces) == 1, f"{path.name}: attesi 1 volto, trovati {len(faces)}"
    return img, faces[0]


@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif_orientation_is_applied(engine, upright, tmp_path, orientation):
    path = tmp_path / f"o{orientation}.jpg"
    save_with_orientation(upright, orientation, path, quality=95)

    img, face = _single_face(engine, path)
    # La foto torna dritta, con le dimensioni della foto dritta...
    assert (img.width, img.height) == upright.size
    assert img.image.size == upright.size
    diff = np.abs(img.rgb.astype(int) - np.asarray(upright).astype(int)).mean()
    assert diff < 4, diff
    # ...e il volto si trova nella stessa posizione.
    _, ref_face = _single_face(engine, PHOTOS / "biden_2013.jpg")
    assert np.allclose(face.bbox, ref_face.bbox, atol=0.01)


@pytest.mark.parametrize("fmt,ext", [("PNG", "png"), ("WEBP", "webp"), ("HEIF", "heic")])
def test_other_formats(engine, upright, tmp_path, fmt, ext):
    path = tmp_path / f"foto.{ext}"
    upright.save(path, format=fmt, **({} if fmt == "PNG" else {"quality": 90}))
    img, face = _single_face(engine, path)
    assert (img.width, img.height) == upright.size
    _, ref_face = _single_face(engine, PHOTOS / "biden_2013.jpg")
    assert np.allclose(face.bbox, ref_face.bbox, atol=0.01)
    assert float(face.embedding @ ref_face.embedding) > 0.9


@pytest.mark.skipif(shutil.which("sips") is None, reason="serve sips di macOS")
def test_heic_with_orientation(engine, upright, tmp_path):
    """HEIC ruotato come lo scrive macOS/iPhone: la rotazione sta nel contenitore HEIF
    (box irot), che libheif applica in lettura; l'EXIF va ignorato per non ruotare due volte."""
    jpg = tmp_path / "ruotata.jpg"
    save_with_orientation(upright, 6, jpg, quality=95)
    path = tmp_path / "ruotata.heic"
    subprocess.run(["sips", "-s", "format", "heic", str(jpg), "--out", str(path)],
                   check=True, capture_output=True)
    img, face = _single_face(engine, path)
    assert (img.width, img.height) == upright.size
    _, ref_face = _single_face(engine, PHOTOS / "biden_2013.jpg")
    assert np.allclose(face.bbox, ref_face.bbox, atol=0.01)


@pytest.mark.parametrize("ext", ["jpg", "png"])
def test_large_photo_is_reduced_and_coordinates_match(engine, upright, tmp_path, ext):
    big = upright.resize((upright.width * 4, upright.height * 4), Image.Resampling.BICUBIC)
    path = tmp_path / f"grande.{ext}"
    big.save(path, quality=90) if ext == "jpg" else big.save(path, compress_level=1)

    img, face = _single_face(engine, path)
    assert (img.width, img.height) == big.size  # dimensioni dell'originale
    assert max(img.image.size) <= 1600 * 2  # immagine di lavoro ridotta
    assert max(img.image.size) >= 1600
    _, ref_face = _single_face(engine, PHOTOS / "biden_2013.jpg")
    # coordinate normalizzate = stessa posizione anche sull'originale 4 volte più grande
    assert np.allclose(face.bbox, ref_face.bbox, atol=0.01)
    x1 = face.bbox[0] * img.width
    assert abs(x1 - ref_face.bbox[0] * upright.width * 4) < 0.01 * img.width


def test_transparency_and_grayscale(engine, upright, tmp_path):
    rgba = upright.convert("RGBA")
    rgba.putalpha(255)
    rgba.save(tmp_path / "rgba.png")
    upright.convert("L").save(tmp_path / "grigio.jpg")
    for name in ("rgba.png", "grigio.jpg"):
        img, _ = _single_face(engine, tmp_path / name)
        assert img.image.mode == "RGB"


def test_unreadable_files_raise_clear_error(tmp_path):
    bad = tmp_path / "rotta.jpg"
    bad.write_bytes(b"niente immagine qui" * 20)
    with pytest.raises(ImageReadError):
        load_image(bad)

    data = (PHOTOS / "powell_2001.jpg").read_bytes()
    cut = tmp_path / "troncata.jpg"
    cut.write_bytes(data[: len(data) // 3])
    with pytest.raises(ImageReadError):
        load_image(cut)

    with pytest.raises(ImageReadError):
        load_image(tmp_path / "non_esiste.jpg")


def test_thumbnail(upright):
    data = make_thumbnail(upright, side=200)
    from io import BytesIO
    thumb = Image.open(BytesIO(data))
    assert thumb.format == "JPEG"
    assert max(thumb.size) == 200
