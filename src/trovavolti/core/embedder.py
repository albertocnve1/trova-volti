"""Impronte dei volti con ArcFace MobileFaceNet (``w600k_mbf.onnx`` di InsightFace buffalo_s).

Il volto viene allineato sui 5 punti chiave con una trasformazione di similarità
(algoritmo di Umeyama, come ``insightface.utils.face_align.norm_crop``), ritagliato a 112x112,
normalizzato con (x - 127.5) / 127.5 e passato al modello. L'impronta (512 numeri) viene
normalizzata a lunghezza 1, così la similarità coseno è un semplice prodotto scalare.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .onnx_runtime import make_session

EMBEDDING_SIZE = 512
CROP_SIZE = 112

# Posizione di riferimento dei 5 punti in un ritaglio ArcFace 112x112.
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)


def umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Trasformazione di similarità (rotazione, scala, traslazione) da ``src`` a ``dst``. 3x3."""
    src = src.astype(np.float64)
    dst = dst.astype(np.float64)
    num, dim = src.shape
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    src_d, dst_d = src - src_mean, dst - dst_mean
    A = dst_d.T @ src_d / num
    d = np.ones((dim,), dtype=np.float64)
    if np.linalg.det(A) < 0:
        d[dim - 1] = -1
    T = np.eye(dim + 1, dtype=np.float64)
    U, S, V = np.linalg.svd(A)
    rank = np.linalg.matrix_rank(A)
    if rank == 0:
        return np.full_like(T, np.nan)
    if rank == dim - 1:
        if np.linalg.det(U) * np.linalg.det(V) > 0:
            T[:dim, :dim] = U @ V
        else:
            s = d[dim - 1]
            d[dim - 1] = -1
            T[:dim, :dim] = U @ np.diag(d) @ V
            d[dim - 1] = s
    else:
        T[:dim, :dim] = U @ np.diag(d) @ V
    scale = 1.0 / src_d.var(axis=0).sum() * (S @ d)
    T[:dim, dim] = dst_mean - scale * (T[:dim, :dim] @ src_mean.T)
    T[:dim, :dim] *= scale
    return T


def align_face(rgb: np.ndarray, kps: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    """Ritaglio allineato ``size`` x ``size`` del volto con punti chiave ``kps`` (5, 2)."""
    M = umeyama(kps, ARCFACE_DST * (size / 112.0))[:2]
    return cv2.warpAffine(rgb, M, (size, size), borderValue=0.0)


class ArcFaceEmbedder:
    def __init__(self, model_path: Path, provider: str = "cpu", intra_threads: int = 1):
        self.session = make_session(model_path, provider, intra_threads)
        # Il modello dichiara un'uscita di forma fissa (1, 512): CoreML la fa rispettare,
        # quindi con CoreML si passa un volto alla volta. Con la CPU si usa un unico lotto.
        self.batch = provider != "coreml"
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        """Impronte normalizzate (N, 512) float32 per ritagli RGB 112x112."""
        if not crops:
            return np.zeros((0, EMBEDDING_SIZE), dtype=np.float32)
        batch = np.stack(crops).astype(np.float32)
        blob = ((batch - 127.5) / 127.5).transpose(0, 3, 1, 2)
        if self.batch:
            feats = self.session.run([self.output_name], {self.input_name: blob})[0]
        else:
            feats = np.concatenate([self.session.run([self.output_name], {self.input_name: blob[i:i + 1]})[0]
                                    for i in range(len(blob))])
        return normalize(feats)


def normalize(feats: np.ndarray) -> np.ndarray:
    feats = np.asarray(feats, dtype=np.float32)
    norms = np.linalg.norm(feats, axis=-1, keepdims=True)
    return feats / np.maximum(norms, 1e-12)
