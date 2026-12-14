"""Lettura delle foto: formati, orientamento EXIF, riduzione e miniature.

Le foto vengono solo lette: nessuna funzione di questo modulo scrive sui file originali.
Le coordinate dei volti si esprimono rispetto all'immagine *orientata* (EXIF applicato);
``LoadedImage`` riporta le dimensioni orientate dell'originale, così un riquadro trovato
sull'immagine ridotta si riporta all'originale con una semplice scala.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pillow_heif
from PIL import Image, ImageOps

from ..config import MAX_SIDE, SUPPORTED_EXTENSIONS, THUMB_SIDE

pillow_heif.register_heif_opener()
# Panorami e scansioni possono superare il limite di sicurezza predefinito di Pillow.
Image.MAX_IMAGE_PIXELS = 500_000_000

_ORIENTATION_TAG = 0x0112
_SWAPS_AXES = {5, 6, 7, 8}


class ImageReadError(Exception):
    """La foto non si può leggere (file danneggiato, formato non supportato, ...)."""


@dataclass
class LoadedImage:
    image: Image.Image  # RGB, orientata, eventualmente ridotta
    width: int  # larghezza dell'originale orientato
    height: int  # altezza dell'originale orientato

    @property
    def rgb(self) -> np.ndarray:
        return np.asarray(self.image)

    @property
    def scale(self) -> float:
        """Rapporto fra immagine di lavoro e originale (<= 1)."""
        return self.image.width / self.width


def is_supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def load_image(path: str | Path, max_side: int = MAX_SIDE) -> LoadedImage:
    """Apre una foto in sola lettura, applica l'orientamento EXIF e la riduce a ``max_side``."""
    try:
        with Image.open(path) as im:
            return _decode(im, max_side)
    except ImageReadError:
        raise
    except Exception as exc:  # Pillow solleva tipi diversi a seconda del formato
        raise ImageReadError(_describe_error(exc)) from exc


def load_image_bytes(data: bytes, max_side: int = MAX_SIDE) -> LoadedImage:
    try:
        with Image.open(io.BytesIO(data)) as im:
            return _decode(im, max_side)
    except Exception as exc:
        raise ImageReadError(_describe_error(exc)) from exc


def _decode(im: Image.Image, max_side: int) -> LoadedImage:
    orientation = _orientation(im)
    w, h = im.size
    if w <= 0 or h <= 0:
        raise ImageReadError("dimensioni non valide")
    orig_w, orig_h = (h, w) if orientation in _SWAPS_AXES else (w, h)

    if getattr(im, "n_frames", 1) > 1:
        im.seek(0)  # immagini animate: solo il primo fotogramma

    # Per i JPEG grandi la libreria decodifica direttamente a 1/2, 1/4 o 1/8:
    # molto più veloce che decodificare tutto e poi ridurre.
    if im.format == "JPEG" and max(w, h) > max_side:
        ratio = max_side / max(w, h)
        im.draft("RGB", (math.ceil(w * ratio), math.ceil(h * ratio)))

    im.load()
    out = ImageOps.exif_transpose(im) if orientation != 1 else im
    out = _to_rgb(out)

    if max(out.size) > max_side:
        ratio = max_side / max(out.size)
        new_size = (max(1, round(out.width * ratio)), max(1, round(out.height * ratio)))
        out = out.resize(new_size, Image.Resampling.BILINEAR, reducing_gap=2.0)
    elif out is im:
        out = out.copy()  # stacca l'immagine dal file, che verrà chiuso

    return LoadedImage(image=out, width=orig_w, height=orig_h)


def _orientation(im: Image.Image) -> int:
    try:
        value = int(im.getexif().get(_ORIENTATION_TAG, 1))
    except Exception:
        return 1
    return value if 1 <= value <= 8 else 1


def _to_rgb(im: Image.Image) -> Image.Image:
    if im.mode == "RGB":
        return im
    if im.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(im, dtype=np.uint32)
        peak = max(int(arr.max()), 1)
        shift = max(0, peak.bit_length() - 8)
        im = Image.fromarray((arr >> shift).astype(np.uint8), mode="L")
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return im.convert("RGB")


def _describe_error(exc: Exception) -> str:
    text = str(exc).strip()
    if isinstance(exc, FileNotFoundError):
        return "file non trovato"
    if isinstance(exc, PermissionError):
        return "permesso negato"
    if "cannot identify image file" in text:
        return "formato non riconosciuto o file danneggiato"
    if "truncated" in text.lower():
        return "file troncato o danneggiato"
    return text or exc.__class__.__name__


def make_thumbnail(image: Image.Image, side: int = THUMB_SIDE, quality: int = 82) -> bytes:
    """Miniatura JPEG (bytes) con lato massimo ``side``."""
    thumb = image.copy()
    thumb.thumbnail((side, side), Image.Resampling.LANCZOS, reducing_gap=3.0)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def crop_face(image: Image.Image, bbox_norm: tuple[float, float, float, float],
              margin: float = 0.35, side: int = 160) -> Image.Image:
    """Ritaglio quadrato attorno a un volto (coordinate normalizzate), per le miniature."""
    W, H = image.size
    x1, y1, x2, y2 = bbox_norm
    cx, cy = (x1 + x2) / 2 * W, (y1 + y2) / 2 * H
    half = max((x2 - x1) * W, (y2 - y1) * H) * (1 + margin) / 2
    box = (round(cx - half), round(cy - half), round(cx + half), round(cy + half))
    crop = image.crop(box)  # le parti fuori dall'immagine diventano nere
    return crop.resize((side, side), Image.Resampling.LANCZOS)
