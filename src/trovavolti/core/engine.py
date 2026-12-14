"""Motore: da una foto ai volti con riquadro e impronta."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import models_dir
from .detector import SCRFDDetector
from .embedder import ArcFaceEmbedder, align_face
from .imageio import LoadedImage, load_image

DETECTOR_FILE = "det_500m.onnx"
EMBEDDER_FILE = "w600k_mbf.onnx"


@dataclass
class Face:
    bbox: tuple[float, float, float, float]  # normalizzato 0..1 rispetto alla foto orientata
    score: float  # confidenza del rilevatore
    embedding: np.ndarray  # (512,) float32, lunghezza 1


class FaceEngine:
    """Rilevamento + impronte. ``analyze`` è sicuro da chiamare da più thread insieme."""

    def __init__(self, model_dir: Path | None = None, provider: str = "cpu", intra_threads: int = 1):
        model_dir = Path(model_dir) if model_dir else models_dir()
        for name in (DETECTOR_FILE, EMBEDDER_FILE):
            if not (model_dir / name).is_file():
                raise FileNotFoundError(f"modello mancante: {model_dir / name}")
        self.provider = provider
        self.detector = SCRFDDetector(model_dir / DETECTOR_FILE, provider, intra_threads)
        self.embedder = ArcFaceEmbedder(model_dir / EMBEDDER_FILE, provider, intra_threads)

    def analyze_array(self, rgb: np.ndarray) -> list[Face]:
        """Volti in un array RGB; riquadri normalizzati rispetto all'array."""
        h, w = rgb.shape[:2]
        dets = self.detector.detect(rgb)
        if not dets:
            return []
        crops = [align_face(rgb, d.kps) for d in dets]
        embs = self.embedder.embed(crops)
        faces = []
        for d, e in zip(dets, embs):
            x1, y1, x2, y2 = (float(v) for v in d.bbox)
            bbox = (_clip(x1 / w), _clip(y1 / h), _clip(x2 / w), _clip(y2 / h))
            faces.append(Face(bbox=bbox, score=d.score, embedding=e))
        return faces

    def analyze_image(self, img: LoadedImage) -> list[Face]:
        # I riquadri normalizzati valgono anche per l'originale: la riduzione è uniforme.
        return self.analyze_array(img.rgb)

    def analyze_file(self, path: str | Path) -> tuple[LoadedImage, list[Face]]:
        img = load_image(path)
        return img, self.analyze_image(img)


def _clip(v: float) -> float:
    return min(1.0, max(0.0, v))
