"""Disegna l'icona dell'app (assets/AppIcon.icns e assets/AppIcon.png).

Riquadro arrotondato in stile macOS con sfumatura blu, una persona stilizzata e gli angoli
gialli del riquadro di rilevamento (lo stesso giallo usato nella griglia dei risultati).

    .venv/bin/python tools/make_icon.py
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
S = 4096  # disegno a 4x e poi riduco: bordi morbidi
K = S / 1024


def px(v: float) -> int:
    return round(v * K)


def gradient(size: int, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> Image.Image:
    col = Image.new("RGB", (1, 256))
    for y in range(256):
        t = y / 255
        col.putpixel((0, y), tuple(round(a + (b - a) * t) for a, b in zip(top, bottom)))
    return col.resize((size, size), Image.Resampling.BICUBIC)


def draw_icon() -> Image.Image:
    # forma del riquadro (proporzioni del modello di icona macOS: 824 px su 1024, raggio 185)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((px(100), px(100), px(924), px(924)), radius=px(185), fill=255)

    # contenuto: sfumatura blu + persona stilizzata, ritagliati sulla forma
    layer = gradient(S, (64, 156, 255), (24, 64, 196)).convert("RGBA")
    d = ImageDraw.Draw(layer)
    white = (255, 255, 255, 240)
    d.rounded_rectangle((px(282), px(640), px(742), px(1000)), radius=px(210), fill=white)  # spalle
    d.ellipse((px(392), px(300), px(632), px(560)), fill=white)  # testa
    content = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    content.paste(layer, (0, 0), mask)

    # angoli gialli del riquadro di rilevamento attorno al volto
    d = ImageDraw.Draw(content)
    yellow = (255, 214, 10, 255)
    x1, y1, x2, y2 = px(338), px(250), px(686), px(612)
    arm, w = px(96), px(34)
    for cx, cy, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        d.rounded_rectangle(_box(cx, cy, cx + sx * arm, cy + sy * w), radius=w // 2, fill=yellow)
        d.rounded_rectangle(_box(cx, cy, cx + sx * w, cy + sy * arm), radius=w // 2, fill=yellow)

    # ombra morbida sotto il riquadro
    shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        (px(100), px(114), px(924), px(938)), radius=px(185), fill=(0, 0, 0, 80))
    canvas = shadow.filter(ImageFilter.GaussianBlur(px(16)))
    canvas.alpha_composite(content)
    return canvas.resize((1024, 1024), Image.Resampling.LANCZOS)


def _box(xa, ya, xb, yb):
    return (min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb))


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    icon = draw_icon()
    icon.resize((512, 512), Image.Resampling.LANCZOS).save(ASSETS / "AppIcon.png")
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "AppIcon.iconset"
        iconset.mkdir()
        for size in (16, 32, 128, 256, 512):
            icon.resize((size, size), Image.Resampling.LANCZOS).save(iconset / f"icon_{size}x{size}.png")
            icon.resize((size * 2, size * 2), Image.Resampling.LANCZOS).save(iconset / f"icon_{size}x{size}@2x.png")
        if shutil.which("iconutil"):
            subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(ASSETS / "AppIcon.icns")], check=True)
        else:
            icon.save(ASSETS / "AppIcon.icns")
    print("icona scritta in", ASSETS)


if __name__ == "__main__":
    main()
