import numpy as np

from dflab.app import calibrate as cal
from dflab.app.calibrate import (aplicar_gate, decide, evaluate, fit_platt, platt,
                                 search_thresholds)


def test_platt_monotono():
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.uniform(2, 4, 100), rng.uniform(-4, -2, 100)])
    labels = np.concatenate([np.ones(100), np.zeros(100)])
    ab = fit_platt(scores, labels)
    p = platt(np.array([3.0, -3.0]), ab)
    assert p[0] > 0.9 and p[1] < 0.1


def test_decide_desacuerdo():
    assert decide(0.9, 0.2, 0.3, 0.7) == "duda"


def test_decide_veredictos():
    assert decide(0.8, 0.75, 0.3, 0.7) == "generado"
    assert decide(0.1, 0.2, 0.3, 0.7) == "real"
    assert decide(0.5, 0.5, 0.3, 0.7) == "duda"
    assert decide(0.1, 0.1, None, 0.7) == "duda"


def _separable(rng, n=200):
    labels = np.concatenate([np.ones(n), np.zeros(n)]).astype(int)
    p = np.where(labels == 1, rng.uniform(0.8, 1.0, 2 * n), rng.uniform(0.0, 0.2, 2 * n))
    channels = np.array(["a", "b"] * n)
    return p, labels, channels


def test_search_separable():
    rng = np.random.default_rng(0)
    p, labels, channels = _separable(rng)
    r = search_thresholds(p, p, labels, channels)
    assert r["low"] is not None and r["high"] is not None
    assert r["acierto_real"] >= 0.9 and r["acierto_generado"] >= 0.9


def test_search_azar():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 400)
    p1, p2 = rng.uniform(size=400), rng.uniform(size=400)
    channels = np.array(["a", "b"] * 200)
    r = search_thresholds(p1, p2, labels, channels)
    assert r["low"] is None and r["high"] is None


def test_search_canal_malo():
    """El criterio global tolera al canal "c" (pequeño, ~77% de acierto);
    solo la regla por canal obliga a endurecer el umbral o a apagar el veredicto."""
    rng = np.random.default_rng(2)
    n_a, n_c = 1000, 200
    p_a = np.concatenate([rng.uniform(0.8, 1.0, n_a), rng.uniform(0.0, 0.2, n_a)])
    y_a = np.concatenate([np.ones(n_a), np.zeros(n_a)]).astype(int)
    y_c = np.concatenate([np.ones(n_c), np.zeros(n_c)]).astype(int)
    # canal "c": 30% de los reales se parecen a un generado (p en 0,5..1)
    p_c = np.where(y_c == 1, rng.uniform(0.5, 1.0, 2 * n_c),
                   np.where(rng.uniform(size=2 * n_c) < 0.3,
                            rng.uniform(0.5, 1.0, 2 * n_c), rng.uniform(0.0, 0.5, 2 * n_c)))
    p = np.concatenate([p_a, p_c])
    labels = np.concatenate([y_a, y_c])
    channels = np.array(["a"] * (2 * n_a) + ["c"] * (2 * n_c))
    r = search_thresholds(p, p, labels, channels)
    assert r["low"] is not None or r["high"] is not None
    gen = np.array([decide(x, x, r["low"], r["high"]) == "generado" for x in p])
    en_c = gen & (channels == "c")
    # con >= 30 casos en "c", el acierto debe ser >= 0,80 (sin la regla, high=0,50 da ~0,77)
    assert en_c.sum() < 30 or (labels[en_c] == 1).mean() >= 0.80
    assert r["high"] is None or r["high"] > 0.5


def test_search_desacuerdo_abstiene():
    rng = np.random.default_rng(3)
    p, labels, channels = _separable(rng)
    p2 = p.copy()
    flip = np.arange(len(p)) % 4 == 0          # un cuarto: detectores en lados opuestos
    p2[flip] = 1.0 - p2[flip]
    r = search_thresholds(p, p2, labels, channels)
    assert r["low"] is not None and r["high"] is not None
    for a, b in zip(p[flip], p2[flip]):
        assert decide(a, b, r["low"], r["high"]) == "duda"
    assert r["abstencion"] >= 0.25 - 1e-9


def test_bootstrap_por_archivo_mas_ancho():
    rng = np.random.default_rng(4)
    n = 300                                    # archivos, 10 filas idénticas cada uno
    lab = rng.integers(0, 2, n)
    ok_f = rng.uniform(size=n) < 0.9           # acierto por archivo
    labels = np.repeat(lab, 10)
    ok = np.repeat(ok_f, 10)
    pred = np.ones(n * 10, bool)
    grupos = np.repeat(np.arange(n), 10)
    fila = cal._ic_inferior(pred, ok, labels, np.arange(n * 10))
    archivo = cal._ic_inferior(pred, ok, labels, grupos)
    assert archivo < fila


def test_gate_test_desactiva():
    rng = np.random.default_rng(5)
    p, labels, channels = _separable(rng)
    grupos = np.arange(len(p))
    r = search_thresholds(p, p, labels, channels, grupos)
    assert r["high"] is not None
    # en "test" los puntajes no separan nada
    pt = rng.uniform(size=len(p))
    thr, des = aplicar_gate(pt, pt, labels, channels, grupos, r["low"], r["high"])
    assert thr["high"] is None and des["high"] == "no cumple en test"
    thr, des = aplicar_gate(p, p, labels, channels, grupos, r["low"], r["high"])
    assert thr["high"] == r["high"] and des == {}


def test_evaluate_umbrales_iguales_no_cuenta_doble():
    p = np.array([0.5, 0.9, 0.1])
    labels = np.array([1, 1, 0])
    e = evaluate(p, p, labels, np.array(["a"] * 3), 0.5, 0.5)
    assert e["abstencion"] == 0.0
    assert e["acierto_generado_sin_ponderar"] == 1.0
    assert e["acierto_real_sin_ponderar"] == 1.0
