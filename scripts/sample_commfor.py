"""Extrae una muestra estratificada de CommunityForensics-Eval a disco.

Usa data/commfor/index.jsonl (de index_commfor.py). Por cada (label, model_name)
toma hasta --per filas al azar (semilla fija) y guarda los bytes originales,
sin recodificar, en data/images/commfor/<label>/<gen>/<archivo>. Escribe
data/images/commfor/sample.csv. Reanudable: omite archivos ya escritos.

    python scripts/sample_commfor.py --per 40
"""
import argparse, io, json, re, zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/images/commfor"
REPO = "datasets/OwensLab/CommunityForensics-Eval/data/"
EXT = {"JPEG": "jpg", "PNG": "png", "TIFF": "tif", "WEBP": "webp", "GIF": "gif", "MPO": "jpg", "BMP": "bmp"}


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = []
    for line in open(ROOT / "data/commfor/index.jsonl"):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # última línea a medio escribir si el índice sigue corriendo
            pass
    groups = defaultdict(list)
    for r in rows:
        groups[(r["label"], r["model_name"])].append(r)
    rng = np.random.default_rng(a.seed)
    pick = []
    for k in sorted(groups, key=str):
        g = sorted(groups[k], key=lambda r: (r["file"], r["row"]))
        pick += [g[i] for i in rng.permutation(len(g))[:a.per]]
    recs = []
    for r in pick:
        # Los reales se agrupan por fuente (RAISE, coco, LAION, FFHQ); el emparejamiento
        # con el generador queda en real_source / paired_gen.
        gen = r["model_name"] if r["label"] == 1 else f"real_{r['real_source']}"
        rel = f"{r['label']}/{safe(gen)}/{safe(r['file'][:-8])}_{r['row']}_{safe(r['image_name'])}"
        rel = str(Path(rel).with_suffix("." + EXT.get(r["format"], "bin")))
        recs.append({**r, "gen": gen, "paired_gen": r["model_name"], "filename": rel})
    s = pd.DataFrame(recs)
    s["split"] = ["cal" if zlib.crc32(f.encode()) % 2 == 0 else "test" for f in s.filename]
    by_file = defaultdict(list)
    for rec in recs:
        if not (OUT / rec["filename"]).exists():
            by_file[rec["file"]].append(rec)
    fs = HfFileSystem()
    for i, (f, items) in enumerate(sorted(by_file.items())):
        with fs.open(REPO + f, "rb", block_size=2**22) as fh:
            pf = pq.ParquetFile(fh)
            starts = np.cumsum([0] + [pf.metadata.row_group(j).num_rows for j in range(pf.num_row_groups)])
            need = defaultdict(list)
            for rec in items:
                rg = int(np.searchsorted(starts, rec["row"], side="right") - 1)
                need[rg].append(rec)
            for rg, rr in need.items():
                col = pf.read_row_group(rg, columns=["image_data"]).column(0)
                for rec in rr:
                    p = OUT / rec["filename"]
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(col[rec["row"] - starts[rg]].as_py())
        print(f"{i + 1}/{len(by_file)} {f}", flush=True)
    s.drop(columns=["file", "row"]).to_csv(OUT / "sample.csv", index=False)
    print("muestra:", len(s), s.groupby("label").size().to_dict(), flush=True)


if __name__ == "__main__":
    main()
