"""Ricerca: ordinamento, miglior volto per foto, soglia."""

from __future__ import annotations

import numpy as np

from trovavolti.core.cache import FaceTable
from trovavolti.core.search import filter_by_threshold, search


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def _table():
    rng = np.random.default_rng(42)
    ref = _unit(rng.normal(size=512))
    noise = [_unit(rng.normal(size=512)) for _ in range(6)]
    # similarità con ref controllata: mescolo ref e rumore ortogonalizzato
    def with_sim(s, n):
        o = n - (n @ ref) * ref
        o /= np.linalg.norm(o)
        return _unit(s * ref + np.sqrt(1 - s * s) * o)

    faces = [
        (0, with_sim(0.20, noise[0])),  # foto 0: due volti, il migliore 0.55
        (0, with_sim(0.55, noise[1])),
        (1, with_sim(0.80, noise[2])),  # foto 1: 0.80
        (2, with_sim(0.38, noise[3])),  # foto 2: esattamente sulla soglia
        (3, with_sim(0.10, noise[4])),  # foto 3: 0.10
    ]
    table = FaceTable(
        paths=["/a/0.jpg", "/a/1.jpg", "/a/2.jpg", "/a/3.jpg"],
        widths=np.array([100, 200, 300, 400]),
        heights=np.array([10, 20, 30, 40]),
        face_photo=np.array([f for f, _ in faces]),
        bboxes=np.array([[i / 10, 0, i / 10 + 0.1, 0.1] for i in range(len(faces))], np.float32),
        embeddings=np.stack([e for _, e in faces]).astype(np.float32),
    )
    return table, ref


def test_ranking_and_best_face():
    table, ref = _table()
    matches = search(table, ref)
    assert [m.path for m in matches] == ["/a/1.jpg", "/a/0.jpg", "/a/2.jpg", "/a/3.jpg"]
    assert np.allclose([m.score for m in matches], [0.80, 0.55, 0.38, 0.10], atol=1e-4)
    best0 = matches[1]
    assert np.allclose(best0.bbox, (0.1, 0, 0.2, 0.1))  # il volto da 0.55, non quello da 0.20
    assert (best0.width, best0.height) == (100, 10)


def test_threshold_filter_is_inclusive_and_cheap():
    table, ref = _table()
    matches = search(table, ref)
    assert [m.path for m in filter_by_threshold(matches, 0.5)] == ["/a/1.jpg", "/a/0.jpg"]
    assert len(filter_by_threshold(matches, matches[2].score)) == 3
    assert filter_by_threshold(matches, 0.9) == []
    assert len(filter_by_threshold(matches, -1.0)) == 4


def test_reference_is_normalized():
    table, ref = _table()
    a = search(table, ref)
    b = search(table, ref * 7.5)
    assert np.allclose([m.score for m in a], [m.score for m in b], atol=1e-6)


def test_empty_table():
    empty = FaceTable([], np.zeros(0), np.zeros(0), np.zeros(0, int),
                      np.zeros((0, 4), np.float32), np.zeros((0, 512), np.float32))
    assert search(empty, np.ones(512)) == []
