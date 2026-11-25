"""Corre detectores sobre el conjunto de verificación independiente (sin reajustar nada).

    python scripts/vv_evaluar.py MODELO [canales...]
MODELO: tropa-voice-mini | mms300m-antideepfake | aasist | w2v2-aasist. Reanudable por canal.
Salida: results/vv_<modelo>_scores.csv (<=4 hilos).
"""
from __future__ import annotations

import sys
import time
import zlib
from pathlib import Path

import pandas as pd

from dflab.channels import apply_chain, load_audio
from dflab.eval_audio import DEFAULT_CHANNELS

R = Path(__file__).resolve().parents[1]
V = R / "data" / "voz_verificacion"


def main() -> None:
    name, chans = sys.argv[1], sys.argv[2:] or DEFAULT_CHANNELS
    m = pd.read_csv(V / "manifest.csv")
    out = R / "results" / f"vv_{name}_scores.csv"
    done = set(pd.read_csv(out).channel.unique()) if out.exists() else set()
    if name in ("tropa-voice-mini", "mms300m-antideepfake"):
        from dflab.detectors_ssl import TorchDetector
        det = TorchDetector(name, 4)
    else:
        from dflab.detectors import OnnxDetector
        det = OnnxDetector(name, threads=4)
    audio = [load_audio(str(V / "audio" / f)) for f in m.filename]
    print(f"{name}: {len(m)} archivos ({(m.label == 0).sum()} reales, {(m.label == 1).sum()} falsos)", flush=True)
    for ch in chans:
        if ch in done:
            continue
        t0 = time.time()
        ys = [apply_chain(x, ch, seed=zlib.crc32(f.encode()) % 2**31) for x, f in zip(audio, m.filename)]
        fs, p = det.score(ys)
        df = m[["filename", "label", "gen"]].copy()
        df.insert(0, "channel", ch)
        df.insert(0, "model", name)
        df["fake_score"], df["p_fake"] = fs, p
        df.to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"[{ch}] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
