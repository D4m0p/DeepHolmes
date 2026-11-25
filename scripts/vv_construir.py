"""Construye el conjunto de verificación independiente de voz (2026-11-23).

Reales: MLS español (test, CC-BY-4.0) + FLEURS es_419 (test, CC-BY-4.0).
Falsas: salida de scripts/vv_generar_fakes.py (Kokoro, MMS-TTS) + Piper (control aparte).
Normalización idéntica para todos: 16 kHz mono, recorte de silencio inicial/final,
primeras 64600 muestras (la ventana de los detectores; descarta la duración como pista)
y RMS fijo a -26 dBFS. Salida: data/voz_verificacion/audio/*.wav + manifest.csv
"""
from __future__ import annotations

import io
import subprocess
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

from dflab.channels import load_audio

R = Path(__file__).resolve().parents[1]
V = R / "data" / "voz_verificacion"
RAW, OUT = V / "raw", V / "audio"
WIN, SR = 64600, 16000
TARGET_DB = -26.0
rng = np.random.default_rng(0)


def a_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    return x.astype(np.float32)


def recortar_silencio(x: np.ndarray, db: float = -40.0, fr: int = 320) -> np.ndarray:
    n = len(x) // fr
    if n < 2:
        return x
    e = 20 * np.log10(np.sqrt((x[: n * fr].reshape(n, fr) ** 2).mean(1)) + 1e-9)
    act = np.where(e > e.max() + db)[0]
    return x[act[0] * fr:(act[-1] + 1) * fr] if len(act) else x


def rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9))


def rasgos(x16: np.ndarray, orig_dur: float, orig_rms: float, orig_sr: int) -> dict:
    n = len(x16) // 320
    fr = 20 * np.log10(np.sqrt((x16[: n * 320].reshape(n, 320) ** 2).mean(1)) + 1e-9)
    sp = np.abs(np.fft.rfft(x16)) ** 2
    f = np.fft.rfftfreq(len(x16), 1 / SR)
    return dict(orig_dur_s=orig_dur, orig_rms_db=orig_rms, orig_sr=orig_sr,
                piso_ruido_db=float(np.percentile(fr, 10) - fr.max()),
                hf_ratio=float(sp[f >= 4000].sum() / sp.sum()))


def procesar(x: np.ndarray, sr: int, nombre: str) -> dict | None:
    od, orms = len(x) / sr, rms_db(x)
    y = recortar_silencio(a_16k(x, sr))
    if len(y) < WIN:
        return None
    y = y[:WIN]
    y = y * (10 ** ((TARGET_DB - rms_db(y)) / 20))
    y = np.clip(y, -1, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    sf.write(OUT / nombre, y, SR, subtype="PCM_16")
    return rasgos(y, od, orms, sr)


def main() -> None:
    rows = []
    # MLS test
    t = pq.read_table(RAW / "multilingual_librispeech/spanish/test-00000-of-00001.parquet").to_pandas()
    t = t[t.audio_duration >= 6].copy()
    t["r"] = rng.random(len(t))
    t = t.sort_values("r").groupby("speaker_id").head(4).head(70)
    for _, r in t.iterrows():
        with tempfile.NamedTemporaryFile(suffix=".opus") as fh:
            fh.write(r.audio["bytes"]); fh.flush()
            x = load_audio(fh.name)
        n = f"real_mls_{r.id}.wav"
        f = procesar(x, SR, n)
        if f:
            rows.append(dict(filename=n, label=0, gen="real_mls", model="", version="MLS Spanish test",
                             licence="CC-BY-4.0", voice="", speaker=r.speaker_id, text=r.transcript, **f))
    # FLEURS es_419 test
    ft = pd.read_csv(RAW / "fleurs/data/es_419/test.tsv", sep="\t", header=None, quoting=3)
    ft = ft[ft[5] >= 6 * SR].drop_duplicates(1)
    ft = ft.iloc[rng.permutation(len(ft))[:85]]
    want = {r[1]: r for _, r in ft.iterrows()}
    tar = RAW / "fleurs/data/es_419/audio/test.tar.gz"
    with tarfile.open(tar, "r:gz") as tf:
        for m in tf:
            b = Path(m.name).name
            if b in want:
                x, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32")
                n = f"real_fleurs_{b}"
                f = procesar(x, sr, n)
                if f:
                    rows.append(dict(filename=n, label=0, gen="real_fleurs", model="", version="FLEURS es_419 test",
                                     licence="CC-BY-4.0", voice=want[b][6], speaker="", text=want[b][2], **f))
    # falsas
    for mf in sorted(RAW.glob("manifest_fakes_raw_*.csv")):
        for _, r in pd.read_csv(mf).iterrows():
            x, sr = sf.read(RAW / "fakes_raw" / r.file, dtype="float32")
            n = "fake_" + r.file
            f = procesar(x, sr, n)
            if f:
                rows.append(dict(filename=n, label=1, gen=r.model.split()[0].lower().replace("-82m", ""),
                                 model=r.model, version=r.version, licence=r.licence, voice=r.voice,
                                 speaker="", text=r.text, **f))
    m = pd.DataFrame(rows)
    m.to_csv(V / "manifest.csv", index=False)
    print(m.groupby(["label", "gen"]).agg(n=("filename", "size"), dur=("orig_dur_s", "mean"),
                                           rms=("orig_rms_db", "mean"), sr=("orig_sr", "mean")))


if __name__ == "__main__":
    main()
