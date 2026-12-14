"""Genera tests/fixtures/insightface_reference.npz con il pacchetto InsightFace ufficiale.

Non fa parte dell'app: serve solo a verificare che il motore di Trova Volti dia gli stessi
risultati di InsightFace. Va eseguito in un ambiente separato con `insightface` installato
(pip install insightface onnxruntime) e i modelli buffalo_s in ~/.insightface/models.

    python tools/make_parity_reference.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from insightface.app import FaceAnalysis  # noqa: E402

from trovavolti.core.imageio import load_image  # noqa: E402

app = FaceAnalysis(name="buffalo_s", allowed_modules=["detection", "recognition"],
                   providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))
out = {}
for path in sorted((ROOT / "tests/fixtures/photos").glob("*.jpg")):
    rgb = load_image(path).rgb
    h, w = rgb.shape[:2]
    faces = app.get(np.ascontiguousarray(rgb[..., ::-1]))  # InsightFace lavora in BGR
    out[path.name] = np.stack([f.normed_embedding for f in faces]) if faces else np.zeros((0, 512))
    out["bbox_" + path.name] = np.array([f.bbox / [w, h, w, h] for f in faces]).reshape(-1, 4)
np.savez(ROOT / "tests/fixtures/insightface_reference.npz", **out)
print("scritto", len(out) // 2, "foto")
