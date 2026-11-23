"""Evaluación de detectores de voz sintética bajo canales reales (fase 0).

    python -m dflab.eval_audio run    --model aasist --n-real 400 --n-fake 400
    python -m dflab.eval_audio report --model aasist

`run` toma una muestra estratificada de HISPASpoof (test), aplica cada canal con
dflab.channels, puntúa con el detector y guarda los puntajes por archivo
(reanudable por canal). `report` calcula, solo sobre la mitad "test" de la
muestra, EER, AUROC, ECE y FPR/FNR con el umbral fijado en audio limpio sobre la
mitad "cal": así se mide cuánto se desajusta un detector ya calibrado.
"""
from __future__ import annotations

import argparse
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from dflab import metrics
from dflab.channels import apply_chain, load_audio

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "hispaspoof" / "detection"
VOX = ROOT / "data" / "voxenes" / "dl" / "voxenes-2026"
RESULTS = ROOT / "results"
DEFAULT_CHANNELS = [
    "clean", "g711_ulaw", "amr_nb", "opus_voice", "opus_voice:bitrate=12000",
    "mp3_64k", "resample_8k", "amr_nb+loss=5", "noise:snr=15,kind=pink",
    "noise:snr=5,kind=pink",
]


def _bucket(name: str, mod: int) -> int:
    return zlib.crc32(name.encode()) % mod


def build_sample(n_real: int, n_fake: int, seed: int = 0) -> pd.DataFrame:
    d = pd.read_csv(DATA / "protocols" / "test_metadata.csv")
    d["gen"] = d.filename.str.extract(r"detection_(.+?)_speaker")[0]
    rng = np.random.default_rng(seed)
    real = d[d.label == 0]
    real = real.iloc[rng.permutation(len(real))[:n_real]]
    fake = d[d.label == 1]
    gens = sorted(fake.gen.unique())
    per = int(np.ceil(n_fake / len(gens)))
    parts = [g.iloc[rng.permutation(len(g))[:per]] for _, g in fake.groupby("gen")]
    s = pd.concat([real, *parts], ignore_index=True)
    s["split"] = ["cal" if _bucket(f, 2) == 0 else "test" for f in s.filename]
    return s


def build_sample_voxenes(n_real: int, n_fake: int, seed: int = 0) -> pd.DataFrame:
    """Muestra de VoxENES (español): `filename` es la ruta relativa a VOX."""
    rng = np.random.default_rng(seed)
    real = sorted(p.relative_to(VOX).as_posix() for p in (VOX / "bonafide" / "spanish").glob("*.wav"))
    real = [real[i] for i in rng.permutation(len(real))[:n_real]]
    fake = sorted(p.relative_to(VOX).as_posix() for p in (VOX / "tts" / "original").glob("*/spanish/*/*.wav"))
    by_gen: dict[str, list[str]] = {}
    for f in fake:
        by_gen.setdefault(f.split("/")[2], []).append(f)
    per = int(np.ceil(n_fake / len(by_gen)))
    fake = [g[i] for g in by_gen.values() for i in rng.permutation(len(g))[:per]]
    s = pd.DataFrame({"filename": real + fake,
                      "label": [0] * len(real) + [1] * len(fake),
                      "gen": ["natural"] * len(real) + [f.split("/")[2] for f in fake]})
    s["split"] = ["cal" if _bucket(f, 2) == 0 else "test" for f in s.filename]
    return s


def _tag(args) -> str:
    return args.model if args.dataset == "hispaspoof" else f"{args.model}_{args.dataset}"


def run(args) -> None:
    from dflab.detectors import OnnxDetector

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{_tag(args)}_scores.csv"
    done = set(pd.read_csv(out).channel.unique()) if out.exists() else set()
    if args.dataset == "voxenes":
        sample = build_sample_voxenes(args.n_real, args.n_fake, args.seed)
        wav_dir = VOX
    else:
        sample = build_sample(args.n_real, args.n_fake, args.seed)
        wav_dir = DATA / "extracted" / "test"
    sample.to_csv(RESULTS / ("sample.csv" if args.dataset == "hispaspoof" else f"sample_{args.dataset}.csv"), index=False)
    print(f"muestra: {len(sample)} archivos "
          f"({(sample.label == 0).sum()} reales, {(sample.label == 1).sum()} sintéticos)", flush=True)
    t0 = time.time()
    audio = [load_audio(str(wav_dir / f)) for f in sample.filename]
    print(f"audio cargado en {time.time() - t0:.0f}s", flush=True)
    det = OnnxDetector(args.model, threads=args.threads)
    for ch in args.channels:
        if ch in done:
            print(f"[{ch}] ya está, se omite", flush=True)
            continue
        t0 = time.time()
        ys = [apply_chain(x, ch, seed=_bucket(f, 2**31)) for x, f in zip(audio, sample.filename)]
        t1 = time.time()
        fake_score, p_fake = det.score(ys)
        df = sample[["filename", "label", "gen", "split"]].copy()
        df.insert(0, "channel", ch)
        df.insert(0, "model", args.model)
        df["fake_score"], df["p_fake"] = fake_score, p_fake
        df.to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"[{ch}] canal {t1 - t0:.0f}s + detector {time.time() - t1:.0f}s", flush=True)


def report(args) -> None:
    df = pd.read_csv(RESULTS / f"{_tag(args)}_scores.csv")
    cal = df[(df.channel == "clean") & (df.split == "cal")]
    thr, _ = None, None
    _, thr = metrics.eer(cal.label.to_numpy(), cal.fake_score.to_numpy())
    rows = []
    for ch, g in df[df.split == "test"].groupby("channel", sort=False):
        y, s, p = g.label.to_numpy(), g.fake_score.to_numpy(), g.p_fake.to_numpy()
        e, _ = metrics.eer(y, s)
        lo, hi = metrics.bootstrap_ci(metrics.eer, y, s)
        fpr, fnr = metrics.rates_at(y, s, thr)
        rows.append({"canal": ch, "EER %": 100 * e, "IC95 %": f"{100 * lo:.1f}-{100 * hi:.1f}",
                     "AUROC": metrics.auroc(y, s), "ECE": metrics.ece(y, p),
                     "FPR@τ_limpio %": 100 * fpr, "FNR@τ_limpio %": 100 * fnr})
    t = pd.DataFrame(rows)
    n = (df[df.split == 'test'].channel == t.canal.iloc[0]).sum()
    md = [f"# {args.model}: {args.dataset} (test), mitad de evaluación, n={n} archivos",
          f"Umbral τ fijado en EER de audio limpio (mitad cal) = {thr:.3f}\n",
          t.to_markdown(index=False, floatfmt=".2f")]
    clean = df[(df.channel == "clean") & (df.split == "test")]
    if len(clean):
        md += ["\n## AUROC por generador (limpio) frente a voz real\n"]
        real = clean[clean.label == 0]
        rows = []
        for gname, g in clean[clean.label == 1].groupby("gen"):
            z = pd.concat([real, g])
            rows.append({"generador": gname, "n": len(g),
                         "AUROC": metrics.auroc(z.label.to_numpy(), z.fake_score.to_numpy())})
        md.append(pd.DataFrame(rows).to_markdown(index=False, floatfmt=".2f"))
    text = "\n".join(md)
    (RESULTS / f"{_tag(args)}_report.md").write_text(text + "\n")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--dataset", choices=["hispaspoof", "voxenes"], default="hispaspoof")
    r.add_argument("--n-real", type=int, default=400)
    r.add_argument("--n-fake", type=int, default=400)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--channels", nargs="+", default=DEFAULT_CHANNELS)
    r.set_defaults(fn=run)
    p = sub.add_parser("report")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", choices=["hispaspoof", "voxenes"], default="hispaspoof")
    p.set_defaults(fn=report)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
