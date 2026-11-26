"""Prepara las referencias de voz para la clonación (MLS test, CC-BY-4.0).

Para cada hablante de los reales del conjunto de verificación elige un clip largo
que NO esté en ese conjunto, y lo guarda como referencia de timbre.
"""
import io
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

R = Path(__file__).resolve().parents[1]
V = R / "data" / "voz_verificacion"
OUT = R / "data" / "voz_clonacion" / "refs"
OUT.mkdir(parents=True, exist_ok=True)

d = pq.read_table(V / "raw/multilingual_librispeech/spanish/test-00000-of-00001.parquet").to_pandas()
m = pd.read_csv(V / "manifest.csv")
usados = set(m[m.gen == "real_mls"].filename.str.removeprefix("real_mls_").str.removesuffix(".wav"))
hablantes = sorted(set(m[m.gen == "real_mls"].filename.str.split("_").str[2]))
n = 0
for h in hablantes:
    c = d[(d.speaker_id.astype(str) == h) & (~d.id.isin(usados)) & d.audio_duration.between(10, 17)]
    if c.empty:
        continue
    r = c.iloc[0]
    x, sr = sf.read(io.BytesIO(r.audio["bytes"]))
    sf.write(OUT / f"ref_{h}.wav", x, sr)
    n += 1
print(n, "referencias")

# Fuentes de voz humana para conversión de voz: clips de los mismos hablantes que no están en el
# conjunto de verificación ni son referencia (el test de MLS solo tiene 20 hablantes)
SRC = R / "data" / "voz_clonacion" / "fuentes"
SRC.mkdir(parents=True, exist_ok=True)
refs_usadas = {p.stem.removeprefix("ref_") for p in OUT.glob("ref_*.wav")}
n = 0
for h in hablantes:
    c = d[(d.speaker_id.astype(str) == h) & (~d.id.isin(usados)) & d.audio_duration.between(8, 15)]
    c = c.iloc[1:2] if len(c) > 1 else c   # la fila 0 fue la referencia
    for _, r in c.iterrows():
        x, sr = sf.read(io.BytesIO(r.audio["bytes"]))
        sf.write(SRC / f"src_{h}.wav", x, sr)
        n += 1
print(n, "fuentes humanas")
