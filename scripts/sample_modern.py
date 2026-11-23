"""Muestra de generadores de 2025 (sin acceso restringido) + reales de CommFor-Eval.

Fuentes (bytes originales, sin recodificar):
  - bitmind/nano-banana (MIT): Nano Banana (Gemini 2.5 Flash Image).
  - ash12321/seedream-4.5-generated-2k (MIT): Seedream 4.5.
  - Rapidata/Imagen4_t2i_human_preference (CDLA-Permissive-2.0): Imagen 4 Ultra,
    GPT-4o, FLUX 1.1 Pro, HiDream-I1, Halfmoon (Reve), Aurora (Grok), Frames.
Reales: las filas label=0 de data/images/commfor/sample.csv (RAISE, COCO, LAION,
FFHQ, no usadas para entrenar CommFor según su ficha), referenciadas con "../commfor/".

    python scripts/sample_modern.py --per 60
"""
import argparse, io, zlib
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/images/modern"
RAPI = {"imagen-4.0-ultra-generate-exp-05-20": "imagen4_ultra", "4o-26-3-25": "gpt4o",
        "flux-1.1-pro": "flux_1.1_pro", "hidream-I1-full": "hidream_i1",
        "halfmoon-4-4-25": "reve_halfmoon", "aurora-20-1-25": "grok_aurora", "frames-23-1-25": "frames"}
EXT = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}


def save(gen: str, idx: str, data: bytes) -> str:
    fmt = Image.open(io.BytesIO(data)).format
    rel = f"1/{gen}/{idx}.{EXT.get(fmt, 'bin')}"
    p = OUT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_bytes(data)
    return rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=60)
    ap.add_argument("--rapidata-shards", type=int, default=8)
    a = ap.parse_args()
    fs, recs = HfFileSystem(), []

    with fs.open("datasets/bitmind/nano-banana/data/train-00000-of-00031.parquet", "rb") as fh:
        t = pq.ParquetFile(fh).read(columns=["id", "image"]).to_pylist()
    for r in t[:a.per]:
        recs.append(("nano_banana", save("nano_banana", f"nb_{r['id']}", r["image"]["bytes"])))
    print("nano_banana", flush=True)

    for i in range(1, a.per + 1):
        p = hf_hub_download("ash12321/seedream-4.5-generated-2k", f"image_{i:04d}.png", repo_type="dataset")
        recs.append(("seedream_4.5", save("seedream_4.5", f"sd45_{i:04d}", Path(p).read_bytes())))
    print("seedream_4.5", flush=True)

    count = {g: 0 for g in RAPI.values()}
    files = sorted(fs.glob("datasets/Rapidata/Imagen4_t2i_human_preference/data/*.parquet"))
    step = max(1, len(files) // a.rapidata_shards)
    for f in files[::step][:a.rapidata_shards]:
        with fs.open(f, "rb", block_size=2**22) as fh:
            pf = pq.ParquetFile(fh)
            for rg in range(pf.num_row_groups):
                t = pf.read_row_group(rg, columns=["image1", "image2", "model1", "model2"]).to_pylist()
                for j, r in enumerate(t):
                    for k in ("1", "2"):
                        g = RAPI.get(r["model" + k])
                        if g and count[g] < a.per:
                            count[g] += 1
                            name = f"rp_{Path(f).stem[-14:]}_{rg}_{j}_{k}"
                            recs.append((g, save(g, name, r["image" + k]["bytes"])))
        print(f.split("/")[-1], count, flush=True)
        if all(v >= a.per for v in count.values()):
            break

    fake = pd.DataFrame(recs, columns=["gen", "filename"]).assign(label=1)
    real = pd.read_csv(ROOT / "data/images/commfor/sample.csv")
    real = real[real.label == 0][["gen", "filename", "label"]].copy()
    real["filename"] = "../commfor/" + real.filename
    s = pd.concat([real, fake], ignore_index=True)
    s["split"] = ["cal" if zlib.crc32(f.encode()) % 2 == 0 else "test" for f in s.filename]
    s.to_csv(OUT / "sample.csv", index=False)
    print("muestra:", s.groupby(["label", "gen"]).size().to_dict(), flush=True)


if __name__ == "__main__":
    main()
