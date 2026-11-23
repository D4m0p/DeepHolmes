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


def _ic_inferior(pred: np.ndarray, ok: np.ndarray, labels: np.ndarray) -> float:
    """Límite inferior del IC95 (bootstrap, semilla 0, clases reponderadas)."""
    rng = np.random.default_rng(0)
    n = len(labels)
    vals = []
    for _ in range(0, N_BOOT, 100):
        idx = rng.integers(0, n, size=(100, n))
        lab = labels[idx]
        n1 = lab.sum(axis=1, keepdims=True)
        w = np.where(lab == 1, 0.5 / np.maximum(n1, 1), 0.5 / np.maximum(n - n1, 1))
        den = (w * pred[idx]).sum(axis=1)
        num = (w * (pred & ok)[idx]).sum(axis=1)
        vals.append(np.where(den > 0, num / np.where(den > 0, den, 1), 0.0))
    return float(np.percentile(np.concatenate(vals), 2.5))


def _cumple(pred, ok, labels, channels, w, ic: bool) -> bool:
    if pred.sum() < MIN_CASOS:
        return False
    a = _acierto(pred, ok, w)
    if a is None or a < IC_MIN:
        return False
    for c in np.unique(channels):
        pc = pred & (channels == c)
        if pc.sum() >= MIN_CASOS and _acierto(pc, ok, w) < PUNTUAL_CANAL:
            return False
    return _ic_inferior(pred, ok, labels) >= IC_MIN if ic else True


def evaluate(p1, p2, labels, channels, low, high) -> dict:
    """Aciertos por veredicto y abstención (todo con clases al 50/50)."""
    p1, p2 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
    labels = np.asarray(labels).astype(int)
    w = _pesos(labels)
    m = (p1 + p2) / 2
    libre = ~_desacuerdo(p1, p2)
    gen = libre & (m >= high) if high is not None else np.zeros(len(m), bool)
    real = libre & (m <= low) if low is not None else np.zeros(len(m), bool)
    return {
        "acierto_real": _acierto(real, labels == 0, w) if low is not None else None,
        "acierto_generado": _acierto(gen, labels == 1, w) if high is not None else None,
        "abstencion": float(w[~(gen | real)].sum()),
    }


def search_thresholds(p1, p2, labels, channels) -> dict:
    """Menor abstención que cumple el criterio; `None` si no hay umbral."""
    p1, p2 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
    labels = np.asarray(labels).astype(int)
    channels = np.asarray(channels)
    w = _pesos(labels)
    m = (p1 + p2) / 2
    libre = ~_desacuerdo(p1, p2)
    high = low = None
    for t in GRILLA[GRILLA >= 0.5]:           # más bajo primero = menos abstención
        if _cumple(libre & (m >= t), labels == 1, labels, channels, w, True):
            high = float(t)
            break
    for t in GRILLA[GRILLA <= 0.5][::-1]:     # más alto primero
        if _cumple(libre & (m <= t), labels == 0, labels, channels, w, True):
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
        m["dataset"] = dataset
        partes.append(m[cols + ["dataset", "label", "split", "fake_score_1", "fake_score_2"]])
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
    return m[["channel", "filename", "label", "split", "fake_score_1", "fake_score_2"]]


def _pista(df: pd.DataFrame, nombres: tuple[str, str]) -> tuple[dict, dict, pd.DataFrame]:
    cal, test = df[df.split == "cal"], df[df.split == "test"]
    ab = [fit_platt(cal[f"fake_score_{i}"].to_numpy(), cal.label.to_numpy()) for i in (1, 2)]
    def probs(d):
        return (platt(d.fake_score_1.to_numpy(), ab[0]), platt(d.fake_score_2.to_numpy(), ab[1]))
    pc = probs(cal)
    r = search_thresholds(*pc, cal.label.to_numpy(), cal.channel.to_numpy())
    pt = probs(test)
    t = evaluate(*pt, test.label.to_numpy(), test.channel.to_numpy(), r["low"], r["high"])
    out = {"platt": {n: list(x) for n, x in zip(nombres, ab)},
           "low": r["low"], "high": r["high"], **t, "n_test": int(len(test))}
    return out, {"ab": ab, "low": r["low"], "high": r["high"]}, df


def calibrar() -> dict:
    voz, _, _ = _pista(_voz(), ("aasist", "w2v2-aasist"))
    imagen, modelo, _ = _pista(_imagen("commfor"), ("commfor384", "commfor_frontier"))
    mod = _imagen("modern")
    mod = mod[(mod.label == 1) | (mod.split == "test")]   # sin reales vistas en cal
    p = [platt(mod[f"fake_score_{i}"].to_numpy(), modelo["ab"][i - 1]) for i in (1, 2)]
    imagen["comprobacion_modern"] = evaluate(
        *p, mod.label.to_numpy(), mod.channel.to_numpy(), modelo["low"], modelo["high"])
    return {"voz": voz, "imagen": imagen}


def resumen(cfg: dict) -> str:
    def f(x):
        return "-" if x is None else f"{x:.3f}"
    lineas = []
    for pista, d in cfg.items():
        act = [v for v, k in (("real", "low"), ("generado", "high")) if d[k] is not None]
        lineas.append(f"{pista}: low={f(d['low'])} high={f(d['high'])} "
                      f"veredictos activos: {', '.join(act) or 'ninguno'}")
        lineas.append(f"  test (n={d['n_test']}): acierto_real={f(d['acierto_real'])} "
                      f"acierto_generado={f(d['acierto_generado'])} abstencion={f(d['abstencion'])}")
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
