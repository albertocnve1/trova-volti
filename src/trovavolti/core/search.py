"""Ricerca di un volto fra le impronte di una cartella (similarità coseno)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cache import FaceTable
from .embedder import normalize


@dataclass(frozen=True)
class Match:
    path: str
    score: float  # similarità coseno del volto più somigliante nella foto (-1..1)
    bbox: tuple[float, float, float, float]  # riquadro normalizzato di quel volto
    width: int  # dimensioni della foto originale (orientata)
    height: int


def search(table: FaceTable, reference: np.ndarray) -> list[Match]:
    """Tutte le foto con almeno un volto, dalla più simile alla meno simile.

    Per ogni foto conta il volto più somigliante. Il filtro per soglia si applica dopo
    (``filter_by_threshold``), così cambiare la soglia non richiede di ricalcolare nulla.
    """
    if table.face_count == 0:
        return []
    ref = normalize(np.asarray(reference, dtype=np.float32).reshape(1, -1))[0]
    sims = table.embeddings @ ref
    order = np.argsort(-sims, kind="stable")
    _, first = np.unique(table.face_photo[order], return_index=True)
    best = order[np.sort(first)]  # migliore volto di ogni foto, in ordine di similarità
    matches = []
    for f in best:
        p = int(table.face_photo[f])
        matches.append(Match(
            path=table.paths[p],
            score=float(sims[f]),
            bbox=tuple(float(v) for v in table.bboxes[f]),
            width=int(table.widths[p]),
            height=int(table.heights[p]),
        ))
    return matches


def filter_by_threshold(matches: list[Match], threshold: float) -> list[Match]:
    """Le foto con similarità >= soglia (``matches`` già ordinati in modo decrescente)."""
    lo, hi = 0, len(matches)
    while lo < hi:
        mid = (lo + hi) // 2
        if matches[mid].score >= threshold:
            lo = mid + 1
        else:
            hi = mid
    return matches[:lo]
