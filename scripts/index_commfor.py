"""Indexa las columnas de metadatos de OwensLab/CommunityForensics-Eval (sin bajar imágenes).

Guarda una línea JSON por fila en data/commfor/index.jsonl; es reanudable por archivo.
"""
import json, sys
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

OUT = Path("data/commfor/index.jsonl")
DONE = Path("data/commfor/index_done.txt")
COLS = ["image_name", "format", "resolution", "model_name", "real_source", "subset", "label", "architecture"]

fs = HfFileSystem()
files = sorted(f for f in fs.ls("datasets/OwensLab/CommunityForensics-Eval/data", detail=False) if f.endswith(".parquet"))
done = set(DONE.read_text().split()) if DONE.exists() else set()
with OUT.open("a") as out, DONE.open("a") as dlog:
    for i, f in enumerate(files):
        name = f.split("/")[-1]
        if name in done:
            continue
        with fs.open(f, "rb", block_size=2**20) as fh:
            rows = pq.ParquetFile(fh).read(columns=COLS).to_pylist()
        for j, r in enumerate(rows):
            r["file"], r["row"] = name, j
            out.write(json.dumps(r) + "\n")
        out.flush()
        dlog.write(name + "\n"); dlog.flush()
        if i % 25 == 0:
            print(i, len(files), flush=True)
print("FIN", flush=True)
