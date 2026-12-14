"""Motore di riconoscimento: stessi risultati di InsightFace e riconoscimento corretto."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import PHOTOS
from trovavolti.core.imageio import load_image

REFERENCE = Path(__file__).parent / "fixtures" / "insightface_reference.npz"


@pytest.fixture(scope="module")
def analyses(engine):
    return {p.name: engine.analyze_image(load_image(p)) for p in sorted(PHOTOS.glob("*.jpg"))}


def test_same_results_as_official_insightface(analyses):
    """Confronto con l'output di insightface.app.FaceAnalysis(buffalo_s) sulle stesse foto
    (generato da tools/make_parity_reference.py)."""
    ref = np.load(REFERENCE)
    for name, faces in analyses.items():
        expected = ref[name]
        expected_boxes = ref["bbox_" + name]
        assert len(faces) == len(expected), name
        for face in faces:
            j = int(np.argmin(np.abs(expected_boxes - np.array(face.bbox)).sum(axis=1)))
            assert np.allclose(face.bbox, expected_boxes[j], atol=1e-3), name
            assert float(face.embedding @ expected[j]) > 0.999, name


def test_embeddings_are_normalized(analyses):
    for faces in analyses.values():
        for f in faces:
            assert f.embedding.shape == (512,)
            assert f.embedding.dtype == np.float32
            assert abs(np.linalg.norm(f.embedding) - 1) < 1e-4
            x1, y1, x2, y2 = f.bbox
            assert 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1


def test_same_person_is_more_similar_than_others(analyses):
    ref = analyses["ref_biden_2021.jpg"][0].embedding
    best = {n: max(float(f.embedding @ ref) for f in fs) for n, fs in analyses.items() if fs}
    assert best["biden_2013.jpg"] > 0.5
    assert best["obama_biden_2015_feb.jpg"] > 0.45
    for other in ("harris_2021.jpg", "michelle_obama_2013.jpg", "bush_2003.jpg",
                  "pence_2017.jpg", "powell_2001.jpg", "kerry_2013.jpg", "ref_obama_2012.jpg"):
        assert best[other] < 0.3, other


def test_no_faces_in_noise(engine):
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    assert engine.analyze_array(noise) == []
    assert engine.analyze_array(np.zeros((300, 200, 3), np.uint8)) == []
