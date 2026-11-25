"""Genera voz sintética para la verificación independiente (2026-11-23).

Textos: frases únicas de FLEURS es_419 `dev.tsv` y `train.tsv` (solo texto; sin las de `test`) (los reales salen de MLS test y
FLEURS test: ningún texto se repite en los reales). Modelos (ninguno está en
HISPASpoof ni en VoxENES):
  - Kokoro-82M v1.0 (hexgrad, Apache-2.0), voces es: ef_dora, em_alex, em_santa
  - MMS-TTS spa (facebook/mms-tts-spa, VITS, CC-BY-NC 4.0: solo evaluación)
Salida: data/voz_verificacion/raw/fakes_raw/*.wav (sr nativo) + manifest_fakes_raw.csv
    python scripts/vv_generar_fakes.py kokoro|mms
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

R = Path(__file__).resolve().parents[1]
RAW = R / "data" / "voz_verificacion" / "raw"
OUT = RAW / "fakes_raw"
torch.set_num_threads(4)
# misaki importa spacy y phonemizer importa segments al cargar; el camino español no los usa
for _n in ("spacy", "segments"):
    sys.modules.setdefault(_n, __import__("types").ModuleType(_n))


def textos() -> list[str]:
    d = pd.read_csv(RAW / "fleurs/data/es_419/dev.tsv", sep="\t", header=None, quoting=3)
    d = pd.concat([d, pd.read_csv(RAW / "fleurs/data/es_419/train.tsv", sep="\t", header=None, quoting=3)])
    t = pd.read_csv(RAW / "fleurs/data/es_419/test.tsv", sep="\t", header=None, quoting=3)
    prohib = set(t[2].astype(str))
    u = [s for s in dict.fromkeys(d[2].astype(str)) if 110 <= len(s) <= 230 and s not in prohib]
    rng = np.random.default_rng(0)
    return [u[i] for i in rng.permutation(len(u))]


def kokoro(tx: list[str]) -> list[dict]:
    from kokoro import KModel, KPipeline
    mdir = R / "models" / "kokoro-82m"
    model = KModel(config=str(mdir / "config.json"),
                   model=str(mdir / "kokoro-v1_0.pth"))
    pipe = KPipeline(lang_code="e", model=model)
    rows = []
    for vi, v in enumerate(["ef_dora", "em_alex", "em_santa"]):
        for k in range(50):
            text = tx[vi * 50 + k]
            audio = np.concatenate([a.numpy() for _, _, a in pipe(text, voice=str(mdir / "voices" / f"{v}.pt"))])
            f = OUT / f"kokoro_{v}_{k:02d}.wav"
            sf.write(f, audio, 24000)
            rows.append(dict(file=f.name, model="Kokoro-82M", version="v1.0 (hexgrad/Kokoro-82M)",
                             licence="Apache-2.0", voice=v, orig_sr=24000, text=text))
            print(f.name, flush=True)
    return rows


def mms(tx: list[str]) -> list[dict]:
    import json

    from transformers import VitsModel
    d = R / "models" / "mms-tts-spa"
    vocab = json.loads((d / "vocab.json").read_text())
    m = VitsModel.from_pretrained(d).eval()

    def ids(text: str) -> torch.Tensor:   # VitsTokenizer: minúsculas, solo caracteres del vocabulario, blanco entre ids
        x = [vocab[c] for c in text.lower() if c in vocab]
        out = [0] * (2 * len(x) + 1)
        out[1::2] = x
        return torch.tensor([out])
    rows = []
    for k in range(60):
        text = tx[150 + k]
        torch.manual_seed(k)
        with torch.inference_mode():
            w = m(input_ids=ids(text)).waveform[0].numpy()
        f = OUT / f"mms_spa_{k:02d}.wav"
        sf.write(f, w, m.config.sampling_rate)
        rows.append(dict(file=f.name, model="MMS-TTS spa (VITS)", version="facebook/mms-tts-spa",
                         licence="CC-BY-NC-4.0 (solo evaluación)", voice="spa-unica",
                         orig_sr=m.config.sampling_rate, text=text))
        print(f.name, flush=True)
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tx = textos()
    print(len(tx), "textos únicos", flush=True)
    rows = {"kokoro": kokoro, "mms": mms}[sys.argv[1]](tx)
    pd.DataFrame(rows).to_csv(RAW / f"manifest_fakes_raw_{sys.argv[1]}.csv", index=False)
