"""Creazione delle sessioni onnxruntime (solo provider locali: CPU o CoreML)."""

from __future__ import annotations

from pathlib import Path

import onnxruntime as ort

# Solo esecuzione locale. onnxruntime include anche un provider "Azure" (remoto):
# non viene mai elencato qui, quindi non può essere usato.
LOCAL_PROVIDERS = ("cpu", "coreml")


def make_session(model_path: Path, provider: str = "cpu", intra_threads: int = 1) -> ort.InferenceSession:
    if provider not in LOCAL_PROVIDERS:
        raise ValueError(f"provider non supportato: {provider}")
    opts = ort.SessionOptions()
    opts.log_severity_level = 3  # solo errori
    opts.intra_op_num_threads = max(1, intra_threads)
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if provider == "coreml":
        providers: list = [
            ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
