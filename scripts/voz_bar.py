"""¿Pasaría un detector de voz el criterio de calibración de la interfaz?

    python scripts/voz_bar.py tropa-voice-mini [mms300m-antideepfake ...]

Lee results/<modelo>_scores.csv y results/<modelo>_voxenes_scores.csv, ajusta
Platt en `cal` (todos los canales juntos, como `dflab.app.calibrate`) y mide en
`test` los veredictos «Parece generado» / «Parece real» con el mismo criterio
(IC95 inferior >= 0,85 por bootstrap por archivo, >= 0,80 por canal, >= 30
casos). Un solo detector: p1 = p2. Solo importa funciones de calibrate.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dflab.app import calibrate as C
from dflab.metrics import auroc

R = Path(__file__).resolve().parents[1] / "results"


def cargar(modelo: str) -> pd.DataFrame:
    partes = []
    for ds, suf in (("hispaspoof", ""), ("voxenes", "_voxenes")):
        f = R / f"{modelo}{suf}_scores.csv"
        if f.exists():
            d = pd.read_csv(f)
            d["grupo"] = ds + "|" + d.filename
            d["dataset"] = ds
            partes.append(d)
    return pd.concat(partes, ignore_index=True)


def barrido(p, labels, canales, grupos, veredicto):
    """Por umbral: casos, acierto 50/50, IC95 inferior, peor canal."""
    filas = []
    for t in C.GRILLA:
        if (veredicto == "generado" and t < 0.5) or (veredicto == "real" and t > 0.5):
            continue
        if veredicto == "generado":
            pred, _ = C._veredictos(p, p, None, t)
        else:
            _, pred = C._veredictos(p, p, t, None)
        ok = labels == (1 if veredicto == "generado" else 0)
        w = C._pesos(labels)
        if pred.sum() == 0:
            continue
        a = C._acierto(pred, ok, w)
        ic = C._ic_inferior(pred, ok, labels, grupos) if pred.sum() >= 5 else float("nan")
        peor = min([C._acierto(pred & (canales == c), ok, w) or 0
                    for c in np.unique(canales) if (pred & (canales == c)).sum() >= C.MIN_CASOS],
                   default=float("nan"))
        filas.append({"umbral": float(t), "n_pred": int(pred.sum()), "acierto": a,
                      "IC95_inf": ic, "peor_canal": peor,
                      "cumple": bool(C.cumple_umbral(p, p, labels, canales, grupos, veredicto, float(t)))})
    return pd.DataFrame(filas)


def analizar(modelo: str, d: pd.DataFrame, nombre: str) -> list[str]:
    cal, test = d[d.split == "cal"], d[d.split == "test"]
    ab = C.fit_platt(cal.fake_score.to_numpy(), cal.label.to_numpy())
    pc, pt = C.platt(cal.fake_score.to_numpy(), ab), C.platt(test.fake_score.to_numpy(), ab)
    lab_t, can_t, gr_t = test.label.to_numpy(), test.channel.to_numpy(), test.grupo.to_numpy()
    md = [f"### {modelo}: {nombre}",
          f"- cal: {cal.grupo.nunique()} archivos; test: {test.grupo.nunique()} archivos "
          f"({int((test.drop_duplicates('grupo').label == 0).sum())} reales, "
          f"{int((test.drop_duplicates('grupo').label == 1).sum())} sintéticos), "
          f"{len(test)} filas (archivo x canal). Platt a={ab[0]:.3f} b={ab[1]:.3f}."]
    cl = test[test.channel == "clean"]
    md.append(f"- AUROC limpio (test, n={len(cl)}): {auroc(cl.label.to_numpy(), cl.fake_score.to_numpy()):.3f}")
    r = C.search_thresholds(pc, pc, cal.label.to_numpy(), cal.channel.to_numpy(), cal.grupo.to_numpy())
    thr, des = C.aplicar_gate(pt, pt, lab_t, can_t, gr_t, r["low"], r["high"])
    md.append(f"- Umbrales buscados en cal: low={r['low']} high={r['high']}; "
              f"tras la compuerta en test: low={thr['low']} high={thr['high']} (desactivado: {des or 'ninguno'})")
    for v in ("generado", "real"):
        b = barrido(pt, lab_t, can_t, gr_t, v)
        md.append(f"\n**Veredicto «{'Parece generado' if v == 'generado' else 'Parece real'}» en test, "
                  f"umbral oráculo (elegido en test: cota optimista).** Mejor IC95 inferior:")
        if len(b) == 0:
            md.append("(sin casos)")
            continue
        best = b.sort_values("IC95_inf", ascending=False).head(3)
        md.append(best.to_markdown(index=False, floatfmt=".3f"))
    # por canal con los umbrales oráculo de mejor IC
    for v in ("generado", "real"):
        b = barrido(pt, lab_t, can_t, gr_t, v)
        if len(b) == 0:
            continue
        t = float(b.sort_values("IC95_inf", ascending=False).iloc[0].umbral)
        pred = C._veredictos(pt, pt, None, t)[0] if v == "generado" else C._veredictos(pt, pt, t, None)[1]
        ok = lab_t == (1 if v == "generado" else 0)
        w = C._pesos(lab_t)
        filas = []
        for c in pd.unique(can_t):
            m = pred & (can_t == c)
            filas.append({"canal": c, "n_pred": int(m.sum()),
                          "acierto": C._acierto(m, ok, w) if m.sum() else float("nan")})
        md.append(f"\nPor canal, «{v}» con umbral {t:.2f} (oráculo):")
        md.append(pd.DataFrame(filas).to_markdown(index=False, floatfmt=".3f"))
    return md


def cruzado(modelo: str, d: pd.DataFrame) -> list[str]:
    """Platt ajustado en un conjunto (cal) y aplicado al otro (test): transferencia de calibración."""
    md = [f"### {modelo}: calibración cruzada (Platt en un conjunto, veredicto en el otro, p=0,5)"]
    filas = []
    for a, b in (("hispaspoof", "voxenes"), ("voxenes", "hispaspoof")):
        cal = d[(d.dataset == a) & (d.split == "cal")]
        te = d[(d.dataset == b) & (d.split == "test")]
        if not len(cal) or not len(te):
            continue
        ab = C.fit_platt(cal.fake_score.to_numpy(), cal.label.to_numpy())
        p = C.platt(te.fake_score.to_numpy(), ab)
        y, can, gr = te.label.to_numpy(), te.channel.to_numpy(), te.grupo.to_numpy()
        w = C._pesos(y)
        for v in ("generado", "real"):
            pred = (p >= 0.5) if v == "generado" else (p < 0.5)
            ok = y == (1 if v == "generado" else 0)
            ic = C._ic_inferior(pred, ok, y, gr)
            peor = min([C._acierto(pred & (can == c), ok, w) for c in np.unique(can) if (pred & (can == c)).sum() >= 30])
            filas.append({"ajuste": a, "aplicado a": b, "veredicto": v, "n_pred": int(pred.sum()),
                          "acierto 50/50": C._acierto(pred, ok, w), "IC95_inf": ic, "peor canal": peor})
    return md + [pd.DataFrame(filas).to_markdown(index=False, floatfmt=".3f"), ""]


def main() -> None:
    for modelo in sys.argv[1:]:
        d = cargar(modelo)
        md = [f"# {modelo}: ¿pasa el criterio de calibración? (2026-11-23)\n"]
        for nombre, sub in [("HISPASpoof", d[d.dataset == "hispaspoof"]),
                            ("VoxENES", d[d.dataset == "voxenes"]), ("ambos juntos", d)]:
            if len(sub):
                md += analizar(modelo, sub, nombre) + [""]
        md += cruzado(modelo, d)
        (R / f"{modelo}_bar.md").write_text("\n".join(md) + "\n")
        print("\n".join(md))


if __name__ == "__main__":
    main()
