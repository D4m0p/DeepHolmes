"""Evalúa los detectores de imagen sobre fotogramas de la submuestra de DF26.

Solo EVALUACIÓN (licencia de DF26): no se entrena, calibra ni fijan umbrales con
estos datos. Se usan tal cual el Platt y el corte 0,5 de config/umbrales.json
(imagen), fijados antes con otros conjuntos.

    python scripts/df26_evaluar.py            # extrae 4 fotogramas por video, puntúa, informa
Salidas: data/df26/scores.csv (fuera de git) y results/df26_informe.md (solo agregados).
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import static_ffmpeg
from PIL import Image

from dflab import metrics
from dflab.app.calibrate import platt

R = Path(__file__).resolve().parents[1]
D = R / "data" / "df26"
FR = D / "frames_muestra"
POS = (0.125, 0.375, 0.625, 0.875)


def extraer(m: pd.DataFrame) -> None:
    static_ffmpeg.add_paths()
    for r in m.itertuples():
        out = FR / r.clip_id
        out.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(POS):
            f = out / f"{r.generator}_{i}.png"
            if f.exists():
                continue
            dur = float(r.duration_sec)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{p * dur:.3f}", "-i",
                            str(D / r.video_path), "-frames:v", "1", str(f)], check=True)


def puntuar(m: pd.DataFrame) -> pd.DataFrame:
    from dflab.image_detectors import CommFor384, CommForFrontier
    dets = {"commfor384": CommFor384(threads=4), "commfor_frontier": CommForFrontier(threads=4)}
    filas = []
    for r in m.itertuples():
        for i in range(len(POS)):
            filas.append((r.video_path, r.clip_id, r.generator, r.generator_access, r.label,
                          r.scenario, i, FR / r.clip_id / f"{r.generator}_{i}.png"))
    df = pd.DataFrame(filas, columns=["video_path", "clip_id", "generator", "access", "label",
                                      "scenario", "frame", "ruta"])
    for n, d in dets.items():
        sc = []
        for k in range(0, len(df), 16):
            imgs = [Image.open(p).convert("RGB") for p in df.ruta[k:k + 16]]
            sc.extend(d.logits(imgs).tolist())
        df[n] = sc
        print(n, "listo", flush=True)
    return df.drop(columns="ruta")


def informe(df: pd.DataFrame) -> str:
    df = df.assign(access=df.access.fillna("n/a"))   # "n/a" de los reales se lee como vacío
    cfg = json.loads((R / "config" / "umbrales.json").read_text())["imagen"]
    for n in ("commfor384", "commfor_frontier"):
        df["p_" + n] = platt(df[n].to_numpy(), tuple(cfg["platt"][n]))
    df["p"] = (df.p_commfor384 + df.p_commfor_frontier) / 2
    v = df.groupby(["video_path", "clip_id", "generator", "access", "label"], as_index=False)[
        ["commfor384", "commfor_frontier", "p_commfor384", "p_commfor_frontier", "p"]].mean()
    real = v[v.label == "real"]
    md = ["# DF26 (submuestra de evaluación): detectores de imagen sobre fotogramas",
          "", f"{len(real)} videos reales y {len(v) - len(real)} falsos; 4 fotogramas por video, "
          "promediados por video. Platt y corte 0,5 de `config/umbrales.json`, sin reajuste. "
          "Solo evaluación (licencia DF26).", "",
          "| Detector | Generador | Acceso | n | AUROC vs reales | Marcados «generado» (p>=0,5) |",
          "|---|---|---|---|---|---|"]
    cols = {"commfor384": "p_commfor384", "commfor_frontier": "p_commfor_frontier", "combinado (app)": "p"}
    src = {"commfor384": "commfor384", "commfor_frontier": "commfor_frontier", "combinado (app)": "p"}
    for n, pc in cols.items():
        md.append(f"| {n} | real (falsos positivos) | - | {len(real)} | - | {np.mean(real[pc] >= 0.5):.2f} |")
        for g, x in v[v.label == "fake"].groupby("generator"):
            z = pd.concat([real, x])
            au = metrics.auroc((z.label == "fake").astype(int).to_numpy(), z[src[n]].to_numpy())
            md.append(f"| {n} | {g} | {x.access.iloc[0]} | {len(x)} | {au:.3f} | {np.mean(x[pc] >= 0.5):.2f} |")
    for acc in ("open", "closed"):
        x = v[(v.label == "fake") & (v.access == acc)]
        z = pd.concat([real, x])
        au = metrics.auroc((z.label == "fake").astype(int).to_numpy(), z["p"].to_numpy())
        md.append(f"| combinado (app) | TODOS {acc} | {acc} | {len(x)} | {au:.3f} | {np.mean(x.p >= 0.5):.2f} |")
    return "\n".join(md) + "\n"


def main() -> None:
    m = pd.read_csv(D / "muestra.csv").merge(
        pd.read_csv(D / "metadata" / "videos.csv")[["video_path", "duration_sec"]], on="video_path")
    extraer(m)
    f = D / "scores.csv"
    df = pd.read_csv(f) if f.exists() else puntuar(m)
    df.to_csv(f, index=False)
    md = informe(df)
    (R / "results" / "df26_informe.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
