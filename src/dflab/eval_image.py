"""Evaluación de detectores de imagen generada bajo canales reales (fase 0).

    python -m dflab.eval_image run    --model commfor384 --dataset commfor
    python -m dflab.eval_image report --model commfor384 --dataset commfor

La muestra vive en data/images/<dataset>/sample.csv (columnas: filename relativo a
esa carpeta, label 0=real 1=generada, gen, split cal/test). `run` aplica cada
canal de dflab.image_channels, puntúa y guarda puntajes por archivo (reanudable
por canal). `report` mide, sobre la mitad "test", AUROC, EER, ECE y FPR/FNR con el
umbral fijado en la imagen limpia de la mitad "cal", igual que en audio.

Advertencia de atajo: en CommunityForensics-Eval las generadas son casi todas PNG
y las reales JPEG/TIFF. Por eso el canal "jpeg=95" (todas a JPEG casi sin
pérdida) es la referencia honesta, no "clean".
"""
from __future__ import annotations

import argparse
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from dflab import metrics
from dflab.image_channels import apply_chain

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "data" / "images"
RESULTS = ROOT / "results"
DEFAULT_CHANNELS = [
    "clean", "jpeg=95", "jpeg=75", "jpeg=50", "whatsapp", "social",
    "resize=512+jpeg=85", "screenshot", "screenshot_jpeg", "crop=10+jpeg=85",
]
Image.MAX_IMAGE_PIXELS = 200_000_000


def _seed(name: str) -> int:
    return zlib.crc32(name.encode()) % 2**31


def _load(path: Path) -> Image.Image:
    im = Image.open(path)
    im.seek(0)  # GIF/MPO: primer cuadro
    return im.convert("RGB")


def _detector(name: str, threads: int):
    if name == "commfor384":
        from dflab.image_detectors import CommFor384
        return CommFor384(threads=threads)
    if name == "commfor_frontier":
        from dflab.image_detectors import CommForFrontier
        return CommForFrontier(threads=threads)
    raise ValueError(f"detector desconocido: {name}")


def run(args) -> None:
    base = IMAGES / args.dataset
    sample = pd.read_csv(base / "sample.csv")
    if args.limit:
        sample = sample.groupby(["label", "gen"], group_keys=False).head(args.limit)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"img_{args.model}_{args.dataset}_scores.csv"
    done = set(pd.read_csv(out).channel.unique()) if out.exists() else set()
    print(f"muestra: {len(sample)} imágenes ({(sample.label == 0).sum()} reales, "
          f"{(sample.label == 1).sum()} generadas)", flush=True)
    det = _detector(args.model, args.threads)
    todo = [c for c in args.channels if c not in done]
    # Se procesa por bloques para no tener miles de imágenes grandes en memoria.
    for ch in todo:
        t0, scores = time.time(), []
        for i in range(0, len(sample), args.chunk):
            part = sample.iloc[i:i + args.chunk]
            ims = [apply_chain(_load(base / f), ch, seed=_seed(f)) for f in part.filename]
            scores.append(det.logits(ims))
        logit = np.concatenate(scores)
        df = sample[["filename", "label", "gen", "split"]].copy()
        df.insert(0, "channel", ch)
        df.insert(0, "model", args.model)
        df["fake_score"], df["p_fake"] = logit, 1 / (1 + np.exp(-(logit + det.bias)))
        df["thr_decision"] = getattr(det, "threshold", 0.5)  # umbral de p que declara el autor
        df.to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"[{ch}] {time.time() - t0:.0f}s", flush=True)


def report(args) -> None:
    tag = f"img_{args.model}_{args.dataset}"
    df = pd.read_csv(RESULTS / f"{tag}_scores.csv")
    dec = float(df.thr_decision.iloc[0]) if "thr_decision" in df else 0.5
    md = [f"# {args.model}: {args.dataset} (mitad test); umbral de decisión del autor p>={dec}"]
    for ref in ["clean", "jpeg=95"]:
        cal = df[(df.channel == ref) & (df.split == "cal")]
        if not len(cal):
            continue
        _, thr = metrics.eer(cal.label.to_numpy(), cal.fake_score.to_numpy())
        rows = []
        for ch, g in df[df.split == "test"].groupby("channel", sort=False):
            y, s, p = g.label.to_numpy(), g.fake_score.to_numpy(), g.p_fake.to_numpy()
            lo, hi = metrics.bootstrap_ci(metrics.auroc, y, s)
            fpr, fnr = metrics.rates_at(y, s, thr)
            fpr5, fnr5 = metrics.rates_at(y, p, dec)
            rows.append({"canal": ch, "AUROC": metrics.auroc(y, s), "IC95": f"{lo:.2f}-{hi:.2f}",
                         "EER %": 100 * metrics.eer(y, s)[0], "ECE": metrics.ece(y, p),
                         f"FPR@τ %": 100 * fpr, f"FNR@τ %": 100 * fnr,
                         "FPR@dec %": 100 * fpr5, "FNR@dec %": 100 * fnr5})
        n = (df[df.split == "test"].channel == "clean").sum()
        md += [f"\n## Umbral τ fijado en EER de `{ref}` (mitad cal) = {thr:.3f}; n={n}\n",
               pd.DataFrame(rows).to_markdown(index=False, floatfmt=".2f")]
    md.append("\n## AUROC por generador frente a todas las reales (mitad test)\n")
    t = df[df.split == "test"]
    real = t[t.label == 0]
    chans = [c for c in ["clean", "jpeg=95", "whatsapp", "screenshot_jpeg"] if c in set(t.channel)]
    rows = []
    for gname, g in t[t.label == 1].groupby("gen"):
        r = {"generador": gname, "n": (g.channel == chans[0]).sum()}
        for c in chans:
            z = pd.concat([real[real.channel == c], g[g.channel == c]])
            r[c] = metrics.auroc(z.label.to_numpy(), z.fake_score.to_numpy())
        rows.append(r)
    md.append(pd.DataFrame(rows).to_markdown(index=False, floatfmt=".2f"))
    md.append(f"\n## Tasa de falsos positivos por fuente real (p>={dec})\n")
    rows = [{"fuente": gname, "n": (g.channel == chans[0]).sum(),
             **{c: 100 * (g[g.channel == c].p_fake >= dec).mean() for c in chans}}
            for gname, g in real.groupby("gen")]
    md.append(pd.DataFrame(rows).to_markdown(index=False, floatfmt=".1f"))
    text = "\n".join(md)
    (RESULTS / f"{tag}_report.md").write_text(text + "\n")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", default="commfor384")
    r.add_argument("--dataset", default="commfor")
    r.add_argument("--threads", type=int, default=8)
    # Las TIFF de RAISE pesan ~70 MB en RGB: con bloques de 64 se agotó la RAM (2026-11-06).
    r.add_argument("--chunk", type=int, default=8)
    r.add_argument("--limit", type=int, default=0, help="máximo por (label, gen); 0 = todo")
    r.add_argument("--channels", nargs="+", default=DEFAULT_CHANNELS)
    r.set_defaults(fn=run)
    p = sub.add_parser("report")
    p.add_argument("--model", default="commfor384")
    p.add_argument("--dataset", default="commfor")
    p.set_defaults(fn=report)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
