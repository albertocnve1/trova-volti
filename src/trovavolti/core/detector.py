"""Rilevatore di volti SCRFD (modello ``det_500m.onnx`` di InsightFace buffalo_s).

Stessa pre-elaborazione e decodifica di ``insightface.model_zoo.scrfd.SCRFD``:
l'immagine viene ridotta mantenendo le proporzioni dentro un quadrato DET_SIZE x DET_SIZE,
normalizzata con (x - 127.5) / 128 e passata al modello; le distanze predette per ogni
ancora diventano riquadri e 5 punti chiave, poi si applica la NMS.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import DET_SIZE, DET_THRESHOLD, NMS_THRESHOLD
from .onnx_runtime import make_session

_STRIDES = (8, 16, 32)
_NUM_ANCHORS = 2


@dataclass
class Detection:
    bbox: np.ndarray  # (4,) x1, y1, x2, y2 in pixel dell'immagine di ingresso
    score: float
    kps: np.ndarray  # (5, 2) occhi, naso, angoli della bocca


class SCRFDDetector:
    def __init__(self, model_path: Path, provider: str = "cpu", intra_threads: int = 1,
                 det_size: int = DET_SIZE, threshold: float = DET_THRESHOLD,
                 nms_threshold: float = NMS_THRESHOLD):
        self.session = make_session(model_path, provider, intra_threads)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        if len(self.output_names) != 9:
            raise RuntimeError("modello SCRFD inatteso: servono 9 uscite (punteggi, riquadri, punti)")
        self.det_size = det_size
        self.threshold = threshold
        self.nms_threshold = nms_threshold
        self._centers: dict[tuple[int, int, int], np.ndarray] = {}

    def detect(self, rgb: np.ndarray) -> list[Detection]:
        """Rileva i volti in un'immagine RGB uint8 (H, W, 3). Coordinate in pixel di ``rgb``."""
        h, w = rgb.shape[:2]
        size = self.det_size
        if h / w > 1.0:
            new_h, new_w = size, int(size / (h / w))
        else:
            new_w, new_h = size, int(size * (h / w))
        new_w, new_h = max(new_w, 1), max(new_h, 1)
        det_scale = new_h / h

        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = cv2.resize(rgb, (new_w, new_h))
        blob = ((canvas.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
        outs = self.session.run(self.output_names, {self.input_name: blob})

        scores_l, boxes_l, kps_l = [], [], []
        for i, stride in enumerate(_STRIDES):
            scores = outs[i].reshape(-1)
            boxes = outs[i + 3] * stride
            kps = outs[i + 6] * stride
            centers = self._anchor_centers(size // stride, size // stride, stride)
            keep = np.where(scores >= self.threshold)[0]
            if keep.size == 0:
                continue
            c = centers[keep]
            b = boxes[keep]
            scores_l.append(scores[keep])
            boxes_l.append(np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1],
                                     c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], axis=-1))
            k = kps[keep].reshape(-1, 5, 2)
            kps_l.append(k + c[:, None, :])

        if not scores_l:
            return []
        scores = np.concatenate(scores_l)
        boxes = np.concatenate(boxes_l) / det_scale
        kpss = np.concatenate(kps_l) / det_scale

        order = scores.argsort()[::-1]
        scores, boxes, kpss = scores[order], boxes[order], kpss[order]
        keep = _nms(boxes, scores, self.nms_threshold)
        return [Detection(bbox=boxes[i].astype(np.float32), score=float(scores[i]),
                          kps=kpss[i].astype(np.float32)) for i in keep]

    def _anchor_centers(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        centers = self._centers.get(key)
        if centers is None:
            grid = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
            centers = (grid * stride).reshape(-1, 2)
            centers = np.repeat(centers, _NUM_ANCHORS, axis=0)
            self._centers[key] = centers
        return centers


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    """NMS classica (convenzione +1 sui lati, come InsightFace). ``scores`` già ordinati."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.arange(len(scores))
    keep: list[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        iou = inter / (areas[i] + areas[rest] - inter)
        order = rest[iou <= threshold]
    return keep
