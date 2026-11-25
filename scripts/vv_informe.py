"""Informe de la verificación independiente: aplica Platt y umbrales fijados en HISPASpoof+VoxENES (cal).

    PYTHONPATH=src python scripts/vv_informe.py MODELO [MODELO ...]
No reajusta nada con el conjunto nuevo. Criterio: dflab.app.calibrate (importado, sin editar).
Salida: results/vv_<modelo>_informe.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from dflab import metrics
from dflab.app import calibrate as C

R = Path(__file__).resolve().parents[1]
V = R / "data" / "voz_verificacion"
N_BOOT = 1000


def cal_pool(m: str) -> pd.DataFrame:
    partes = []
    for ds, suf in (("hispaspoof", ""), ("voxenes", "_voxenes")):
        f = R / "results" / f"{m}{suf}_scores.csv"
        if f.exists():
            d = pd.read_csv(f)
            d = d[d.split == "cal"].copy()
            d["grupo"] = ds + "|" + d.filename
            partes.append(d)
    return pd.concat(partes, ignore_index=True)


def boot_auroc(y, s, g, rng):
    ug, inv = np.unique(g, return_inverse=True)
    idx = [np.where(inv == k)[0] for k in range(len(ug))]
    v = []
    for _ in range(N_BOOT):
        sel = np.concatenate([idx[i] for i in rng.integers(0, len(ug), len(ug))])
        if len(np.unique(y[sel])) == 2:
            v.append(metrics.auroc(y[sel], s[sel]))
    return np.percentile(v, [2.5, 97.5])


def informe(m: str) -> str:
    cal = cal_pool(m)
    ab = C.fit_platt(cal.fake_score.to_numpy(), cal.label.to_numpy())
    pc = C.platt(cal.fake_score.to_numpy(), ab)
    r = C.search_thresholds(pc, pc, cal.label.to_numpy(), cal.channel.to_numpy(), cal.grupo.to_numpy())
    low, high = r["low"], r["high"]
    d = pd.read_csv(R / "results" / f"vv_{m}_scores.csv")
    man = pd.read_csv(V / "manifest.csv")
    d["p"] = C.platt(d.fake_score.to_numpy(), ab)
    y, ch, gr = d.label.to_numpy(), d.channel.to_numpy(), d.filename.to_numpy()
    p = d.p.to_numpy()
    rng = np.random.default_rng(0)
    nf = d.filename.nunique()
    md = [f"# {m}: verificación independiente (sin reajuste)",
          f"- Platt (cal HISPASpoof+VoxENES, {cal.grupo.nunique()} archivos, {cal.channel.nunique()} canales): a={ab[0]:.3f} b={ab[1]:.3f}; "
          f"umbrales buscados en cal: low={low} high={high}",
          f"- Conjunto nuevo: {nf} archivos ({int((d[d.channel == d.channel.iloc[0]].label == 0).sum())} reales, "
          f"{int((d[d.channel == d.channel.iloc[0]].label == 1).sum())} sintéticos), canales: {d.channel.nunique()}", ""]
    # discriminación por canal
    rows = []
    for c, g in d.groupby("channel", sort=False):
        yy, ss = g.label.to_numpy(), g.fake_score.to_numpy()
        lo, hi = boot_auroc(yy, ss, g.filename.to_numpy(), rng)
        e, _ = metrics.eer(yy, ss)
        rows.append({"canal": c, "AUROC": metrics.auroc(yy, ss), "IC95": f"{lo:.3f}-{hi:.3f}", "EER %": 100 * e})
    md += ["## Discriminación por canal (IC95 bootstrap por archivo)", pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f"), ""]
    # veredictos
    gen, real = C._veredictos(p, p, low, high)
    w = C._pesos(y)
    md.append("## Veredictos con los umbrales fijados en cal (sin reajustar)")
    for v, pred, t in (("generado", gen, high), ("real", real, low)):
        if t is None:
            md.append(f"- «Parece {v}»: no hay umbral que cumpla el criterio en cal: el veredicto estaría apagado.")
            continue
        ok = y == (1 if v == "generado" else 0)
        a, ic = C._acierto(pred, ok, w), C._ic_inferior(pred, ok, y, gr)
        cumple = C.cumple_umbral(p, p, y, ch, gr, v, t)
        peor = min([C._acierto(pred & (ch == c), ok, w) for c in np.unique(ch) if (pred & (ch == c)).sum() >= C.MIN_CASOS] or [np.nan])
        md.append(f"- «Parece {v}» (umbral {t}): n_pred={int(pred.sum())}, acierto 50/50={a:.3f}, IC95 inf={ic:.3f}, "
                  f"peor canal={peor:.3f} -> **{'CUMPLE' if cumple else 'NO CUMPLE'}** (IC inf >= 0,85 y canal >= 0,80 con >= 30)")
        rows = []
        for c in pd.unique(ch):
            mk = pred & (ch == c)
            rows.append({"canal": c, "n_pred": int(mk.sum()), "acierto": C._acierto(mk, ok, w) if mk.sum() else np.nan})
        md += ["", pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f"), ""]
    # por generador
    rows = []
    for gname, g in d.groupby("gen"):
        pg = g.p.to_numpy()
        gg, rr = C._veredictos(pg, pg, low, high)
        cl = g[g.channel == "clean"]
        pcl = cl.p.to_numpy()
        gcl, rcl = C._veredictos(pcl, pcl, low, high)
        rows.append({"origen": gname, "label": int(g.label.iloc[0]), "archivos": g.filename.nunique(),
                     "% «generado» (todos los canales)": 100 * gg.mean(), "% «real» (todos)": 100 * rr.mean(),
                     "% «generado» (clean)": 100 * gcl.mean(), "% «real» (clean)": 100 * rcl.mean(),
                     "puntaje medio clean": cl.fake_score.mean()})
    md += ["## Por generador / fuente de reales (tasas de veredicto)", pd.DataFrame(rows).to_markdown(index=False, floatfmt=".1f"), ""]
    rows = []
    cl = d[d.channel == "clean"]
    real = cl[cl.label == 0]
    for gname, g in cl[cl.label == 1].groupby("gen"):
        z = pd.concat([real, g])
        rows.append({"generador": gname, "n fake": len(g), "AUROC vs todas las reales (clean)": metrics.auroc(z.label.to_numpy(), z.fake_score.to_numpy())})
    for rs in real.gen.unique():
        z = pd.concat([real[real.gen == rs], cl[cl.label == 1]])
        rows.append({"generador": f"todas las falsas vs {rs}", "n fake": int((cl.label == 1).sum()),
                     "AUROC vs todas las reales (clean)": metrics.auroc(z.label.to_numpy(), z.fake_score.to_numpy())})
    md += [pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f"), ""]
    # confusiones
    mm = cl.merge(man, on="filename", suffixes=("", "_m"))
    rows = []
    for f in ("orig_dur_s", "orig_rms_db", "orig_sr", "piso_ruido_db", "hf_ratio"):
        x = mm[f].to_numpy(float)
        a = metrics.auroc(mm.label.to_numpy(), x)
        sr_ = [spearmanr(mm[mm.label == k].fake_score, mm[mm.label == k][f])[0] for k in (0, 1)]
        rows.append({"rasgo": f, "AUROC del rasgo solo": a, "Spearman con puntaje (reales)": sr_[0], "Spearman con puntaje (falsas)": sr_[1]})
    md += ["## Atajos: ¿explican la clase o el puntaje la duración, el nivel, la frecuencia de origen, el piso de ruido o el contenido en alta frecuencia?",
           "(clean; AUROC 0,5 = sin información; los rasgos orig_* son del audio antes de normalizar)",
           pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f"), ""]
    return "\n".join(md)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        t = informe(m)
        (R / "results" / f"vv_{m}_informe.md").write_text(t + "\n")
        print(t)
