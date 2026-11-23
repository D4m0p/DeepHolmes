"""Calibración de umbrales con abstención para la interfaz pública.

Cada detector se calibra por separado con Platt sobre `fake_score` (escala
cruda) en la mitad `cal`; el puntaje de la pista es el promedio de las dos
probabilidades. Los umbrales bajo y alto se buscan en `cal` y la tasa de
acierto se reporta en `test`. Convención: label 1 = sintético.

Las tasas se miden con las clases reponderadas al 50/50 (peso 0,5/n_clase).
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

RAIZ = Path(__file__).resolve().parents[3]
MIN_CASOS = 30          # no abstenidos mínimos (total y por canal)
IC_MIN = 0.85           # límite inferior del IC95 exigido
PUNTUAL_CANAL = 0.80    # estimación puntual exigida por canal
OBJETIVO = 0.90
N_BOOT = 1000
GRILLA = np.round(np.arange(0.01, 1.0, 0.01), 2)


def fit_platt(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """(a, b) tal que p = sigmoid(a*score + b); clases balanceadas."""
    clf = LogisticRegression(C=1e6, class_weight="balanced", max_iter=1000)
    clf.fit(np.asarray(scores, dtype=float).reshape(-1, 1), np.asarray(labels).astype(int))
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])


def platt(scores: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    return expit(ab[0] * np.asarray(scores, dtype=float) + ab[1])


def _desacuerdo(p1, p2) -> np.ndarray:
    """Lados opuestos de 0,5 con más de 0,3 de diferencia."""
    p1, p2 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
    return ((p1 - 0.5) * (p2 - 0.5) < 0) & (np.abs(p1 - p2) > 0.3)


def decide(p1: float, p2: float, low: float | None, high: float | None
           ) -> Literal["real", "duda", "generado"]:
    if _desacuerdo(p1, p2):
        return "duda"
    m = (p1 + p2) / 2
    if high is not None and m >= high:
        return "generado"
    if low is not None and m <= low:
        return "real"
    return "duda"


def _pesos(labels: np.ndarray) -> np.ndarray:
    n1 = int(labels.sum())
    n0 = len(labels) - n1
    return np.where(labels == 1, 0.5 / max(n1, 1), 0.5 / max(n0, 1))


def _acierto(pred: np.ndarray, ok: np.ndarray, w: np.ndarray) -> float | None:
    den = float(w[pred].sum())
    return float(w[pred & ok].sum() / den) if den > 0 else None


def _ic_inferior(pred: np.ndarray, ok: np.ndarray, labels: np.ndarray,
                 groups: np.ndarray) -> float:
    """Límite inferior del IC95: bootstrap por grupo (archivo), semilla 0.

    Cada archivo aparece una vez por canal, así que se remuestrean archivos
    completos; las clases se reponderan al 50/50 en cada remuestreo.
    """
    rng = np.random.default_rng(0)
    _, g = np.unique(groups, return_inverse=True)
    ng = int(g.max()) + 1
    uno = labels == 1
    def suma(mask):
        return np.bincount(g, weights=mask.astype(float), minlength=ng)
    # por grupo: filas de cada clase, aciertos y predichos de cada clase
    agg = np.stack([suma(uno), suma(~uno), suma(pred & ok & uno), suma(pred & ok & ~uno),
                    suma(pred & uno), suma(pred & ~uno)], axis=1)
    vals = []
    for _ in range(0, N_BOOT, 100):
        t = agg[rng.integers(0, ng, size=(100, ng))].sum(axis=1)
        w1, w0 = 0.5 / np.maximum(t[:, 0], 1), 0.5 / np.maximum(t[:, 1], 1)
        den = w1 * t[:, 4] + w0 * t[:, 5]
        num = w1 * t[:, 2] + w0 * t[:, 3]
        vals.append(np.where(den > 0, num / np.where(den > 0, den, 1), 0.0))
    return float(np.percentile(np.concatenate(vals), 2.5))


def _cumple(pred, ok, labels, channels, w, groups, ic: bool = True) -> bool:
    if pred.sum() < MIN_CASOS:
        return False
    a = _acierto(pred, ok, w)
    if a is None or a < IC_MIN:
        return False
    for c in np.unique(channels):
        pc = pred & (channels == c)
        if pc.sum() >= MIN_CASOS and _acierto(pc, ok, w) < PUNTUAL_CANAL:
            return False
    return _ic_inferior(pred, ok, labels, groups) >= IC_MIN if ic else True


def _veredictos(p1, p2, low, high) -> tuple[np.ndarray, np.ndarray]:
    """Máscaras (generado, real) iguales a `decide`: generado gana en m >= high."""
    p1, p2 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
    m = (p1 + p2) / 2
    libre = ~_desacuerdo(p1, p2)
    gen = libre & (m >= high) if high is not None else np.zeros(len(m), bool)
    real = libre & (m <= low) if low is not None else np.zeros(len(m), bool)
    return gen, real & ~gen


def cumple_umbral(p1, p2, labels, channels, groups, veredicto: str, t: float) -> bool:
    """Criterio completo para un veredicto con el umbral `t` sobre estos datos."""
    labels = np.asarray(labels).astype(int)
    if veredicto == "generado":
        pred, _ = _veredictos(p1, p2, None, t)
    else:
        _, pred = _veredictos(p1, p2, t, None)
    ok = labels == (1 if veredicto == "generado" else 0)
    return _cumple(pred, ok, labels, np.asarray(channels), _pesos(labels),
                   np.asarray(groups))


def evaluate(p1, p2, labels, channels, low, high) -> dict:
    """Aciertos y abstención: al 50/50 y sin ponderar (proporción real)."""
    labels = np.asarray(labels).astype(int)
    w = _pesos(labels)
    u = np.ones(len(labels))
    gen, real = _veredictos(p1, p2, low, high)
    def ac(pred, ok, pesos, activo):
        return _acierto(pred, ok, pesos) if activo else None
    return {
        "acierto_real": ac(real, labels == 0, w, low is not None),
        "acierto_generado": ac(gen, labels == 1, w, high is not None),
        "acierto_real_sin_ponderar": ac(real, labels == 0, u, low is not None),
        "acierto_generado_sin_ponderar": ac(gen, labels == 1, u, high is not None),
        "abstencion": float((~(gen | real)).mean()),
        "abstencion_50_50": float(w[~(gen | real)].sum()),
    }


def por_canal(p1, p2, labels, channels, low, high) -> dict:
    labels = np.asarray(labels).astype(int)
    channels = np.asarray(channels)
    p1, p2 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
    out = {}
    for c in np.unique(channels):
        s = channels == c
        gen, real = _veredictos(p1[s], p2[s], low, high)
        lab = labels[s]
        w = _pesos(labels)[s]
        out[str(c)] = {
            "acierto_real": _acierto(real, lab == 0, w) if low is not None else None,
            "acierto_generado": _acierto(gen, lab == 1, w) if high is not None else None,
            "n_real": int(real.sum()), "n_generado": int(gen.sum()),
            "abstencion": float((~(gen | real)).mean()),
        }
    return out


def search_thresholds(p1, p2, labels, channels, groups=None) -> dict:
    """Menor abstención que cumple el criterio; `None` si no hay umbral.

    `groups` identifica el archivo de cada fila (para el bootstrap por archivo);
    sin él, cada fila es su propio grupo.
    """
    labels = np.asarray(labels).astype(int)
    if groups is None:
        groups = np.arange(len(labels))
    high = low = None
    for t in GRILLA[GRILLA >= 0.5]:           # más bajo primero = menos abstención
        if cumple_umbral(p1, p2, labels, channels, groups, "generado", float(t)):
            high = float(t)
            break
    for t in GRILLA[GRILLA <= 0.5][::-1]:     # más alto primero
        if cumple_umbral(p1, p2, labels, channels, groups, "real", float(t)):
            low = float(t)
            break
    return {"low": low, "high": high, **evaluate(p1, p2, labels, channels, low, high)}


# --- carga de datos -------------------------------------------------------

def _leer(nombre: str) -> pd.DataFrame:
    return pd.read_csv(RAIZ / "results" / nombre)


def _voz() -> pd.DataFrame:
    partes = []
    for dataset, suf in (("hispaspoof", ""), ("voxenes", "_voxenes")):
        a = _leer(f"aasist{suf}_scores.csv")
        b = _leer(f"w2v2-aasist{suf}_scores.csv")
        cols = ["channel", "filename"]
        m = a.merge(b, on=cols, suffixes=("_1", "_2"))
        m = m.rename(columns={"label_1": "label", "split_1": "split"})
        m["grupo"] = dataset + "|" + m["filename"]
        partes.append(m[cols + ["grupo", "label", "split", "fake_score_1", "fake_score_2"]])
    return pd.concat(partes, ignore_index=True)


def _imagen(corpus: str) -> pd.DataFrame:
    a = _leer(f"img_commfor384_{corpus}_scores.csv")
    b = _leer(f"img_commfor_frontier_{corpus}_scores.csv")
    for d in (a, b):
        d["filename"] = d["filename"].str.replace("../commfor/", "", regex=False)
    m = a.merge(b, on=["channel", "filename"], suffixes=("_1", "_2"))
    m = m.rename(columns={"label_1": "label"})
    base = m["filename"].str.rsplit("/", n=1).str[-1]
    crc = base.map(lambda s: zlib.crc32(s.encode()))
    m["split"] = np.where(crc % 2 == 0, "cal", "test")
    m["grupo"] = base
    return m[["channel", "filename", "grupo", "label", "split", "fake_score_1", "fake_score_2"]]


def aplicar_gate(p1, p2, labels, channels, groups, low, high) -> tuple[dict, dict]:
    """Exige el criterio completo en `test`; si falla, el veredicto se apaga."""
    thr = {"low": low, "high": high}
    desactivado = {}
    for k, v in (("low", "real"), ("high", "generado")):
        if thr[k] is None:
            desactivado[k] = "no cumple en cal"
        elif not cumple_umbral(p1, p2, labels, channels, groups, v, thr[k]):
            desactivado[k] = "no cumple en test"
            thr[k] = None
    return thr, desactivado


def _pista(df: pd.DataFrame, nombres: tuple[str, str]) -> tuple[dict, dict]:
    cal, test = df[df.split == "cal"], df[df.split == "test"]
    ab = [fit_platt(cal[f"fake_score_{i}"].to_numpy(), cal.label.to_numpy()) for i in (1, 2)]
    def probs(d):
        return (platt(d.fake_score_1.to_numpy(), ab[0]), platt(d.fake_score_2.to_numpy(), ab[1]))
    r = search_thresholds(*probs(cal), cal.label.to_numpy(), cal.channel.to_numpy(),
                          cal.grupo.to_numpy())
    pt = probs(test)
    args = (test.label.to_numpy(), test.channel.to_numpy())
    thr, desactivado = aplicar_gate(*pt, *args, test.grupo.to_numpy(), r["low"], r["high"])
    t = evaluate(*pt, *args, thr["low"], thr["high"])
    out = {"platt": {n: list(x) for n, x in zip(nombres, ab)},
           "low": thr["low"], "high": thr["high"], **t, "n_test": int(len(test)),
           "desactivado": desactivado,
           "por_canal": por_canal(*pt, *args, thr["low"], thr["high"])}
    return out, {"ab": ab, "low": thr["low"], "high": thr["high"]}


def calibrar() -> dict:
    voz, _ = _pista(_voz(), ("aasist", "w2v2-aasist"))
    imagen, modelo = _pista(_imagen("commfor"), ("commfor384", "commfor_frontier"))
    mod = _imagen("modern")
    mod = mod[(mod.label == 1) | (mod.split == "test")]   # sin reales vistas en cal
    p = [platt(mod[f"fake_score_{i}"].to_numpy(), modelo["ab"][i - 1]) for i in (1, 2)]
    imagen["comprobacion_modern"] = evaluate(
        *p, mod.label.to_numpy(), mod.channel.to_numpy(), modelo["low"], modelo["high"])
    notas = ("abstencion: proporcion real sin ponderar; abstencion_50_50: con las clases "
             "ponderadas al 50/50. Igual para acierto_*_sin_ponderar frente a acierto_*.")
    return {"notas": notas, "voz": voz, "imagen": imagen}


def resumen(cfg: dict) -> str:
    def f(x):
        return "-" if x is None else f"{x:.3f}"
    lineas = []
    for pista, d in cfg.items():
        if pista == "notas":
            continue
        act = [v for v, k in (("real", "low"), ("generado", "high")) if d[k] is not None]
        lineas.append(f"{pista}: low={f(d['low'])} high={f(d['high'])} "
                      f"veredictos activos: {', '.join(act) or 'ninguno'}")
        lineas.append(f"  test (n={d['n_test']}): acierto_real={f(d['acierto_real'])} "
                      f"acierto_generado={f(d['acierto_generado'])} abstencion={f(d['abstencion'])} "
                      f"(50/50: {f(d['abstencion_50_50'])})")
        if d["desactivado"]:
            lineas.append(f"  desactivado: {d['desactivado']}")
        if "comprobacion_modern" in d:
            c = d["comprobacion_modern"]
            lineas.append(f"  modern: acierto_real={f(c['acierto_real'])} "
                          f"acierto_generado={f(c['acierto_generado'])} abstencion={f(c['abstencion'])}")
    return "\n".join(lineas)


def main() -> None:
    cfg = calibrar()
    destino = RAIZ / "config" / "umbrales.json"
    destino.parent.mkdir(exist_ok=True)
    destino.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    print(resumen(cfg))
    print(f"escrito: {destino}")


if __name__ == "__main__":
    main()
