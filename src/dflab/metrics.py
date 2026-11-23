"""Métricas de detección. Convención: y=1 es sintético (positivo), y=0 es real.

`fake_score` es cualquier puntaje donde mayor = más probable sintético.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def eer(y: np.ndarray, fake_score: np.ndarray) -> tuple[float, float]:
    """Devuelve (EER, umbral) donde FPR == FNR."""
    fpr, tpr, thr = roc_curve(y, fake_score)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def auroc(y: np.ndarray, fake_score: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, fake_score))


def rates_at(y: np.ndarray, fake_score: np.ndarray, thr: float) -> tuple[float, float]:
    """(FPR, FNR) al umbral dado: se declara sintético si score >= thr."""
    pred = fake_score >= thr
    real, fake = y == 0, y == 1
    fpr = float(pred[real].mean()) if real.any() else float("nan")
    fnr = float((~pred[fake]).mean()) if fake.any() else float("nan")
    return fpr, fnr


def ece(y: np.ndarray, p_fake: np.ndarray, bins: int = 15) -> float:
    """Error de calibración esperado sobre la clase predicha."""
    pred = (p_fake >= 0.5).astype(int)
    conf = np.where(pred == 1, p_fake, 1.0 - p_fake)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def bootstrap_ci(fn, y: np.ndarray, *arrays: np.ndarray, n: int = 200,
                 seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Intervalo percentil de fn(y, *arrays) remuestreando archivos."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        v = fn(y[idx], *(a[idx] for a in arrays))
        vals.append(v[0] if isinstance(v, tuple) else v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))
