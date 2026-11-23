"""Detectores de voz sintética preentrenados (ONNX, CPU).

Ambos modelos de SpeechAntiSpoofingBenchmarks reciben una ventana fija de
64600 muestras a 16 kHz y devuelven 2 logits; el logit de la clase 1 es
"auténtico" (mayor = más auténtico). Ventana determinista: primeras 64600
muestras, repetidas en bucle si el audio es más corto (igual que `pad` de los
repos originales).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

WINDOW = 64600
# DFLAB_MODELOS_DIR permite ubicar los pesos fuera del repositorio (p. ej. en un contenedor).
ROOT = Path(os.environ.get("DFLAB_MODELOS_DIR") or Path(__file__).resolve().parents[2] / "models")
MODELS = {
    "aasist": ROOT / "aasist" / "aasist.onnx",
    "w2v2-aasist": ROOT / "w2v2-aasist" / "w2v2-aasist.onnx",
}


def _window(x: np.ndarray) -> np.ndarray:
    if len(x) >= WINDOW:
        return x[:WINDOW]
    reps = int(np.ceil(WINDOW / max(len(x), 1)))
    return np.tile(x, reps)[:WINDOW]


class OnnxDetector:
    def __init__(self, name: str, threads: int = 8):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.name = name
        self.session = ort.InferenceSession(str(MODELS[name]), opts,
                                            providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def logits(self, wavs: list[np.ndarray], batch: int = 8) -> np.ndarray:
        out = []
        for i in range(0, len(wavs), batch):
            x = np.stack([_window(w.astype(np.float32)) for w in wavs[i:i + batch]])
            out.append(self.session.run(None, {self.input: x})[0])
        return np.concatenate(out)

    def score(self, wavs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve (fake_score, p_fake). fake_score = -logit_auténtico."""
        lg = self.logits(wavs)
        z = lg - lg.max(axis=1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        return -lg[:, 1], p[:, 0]
