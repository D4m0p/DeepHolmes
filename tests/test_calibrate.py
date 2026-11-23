import numpy as np

from dflab.app.calibrate import decide, fit_platt, platt, search_thresholds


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
    rng = np.random.default_rng(2)
    p, labels, channels = _separable(rng, 200)
    n_b = 600                      # canal "b": al azar, con casos de sobra
    p = np.concatenate([p, rng.uniform(size=n_b)])
    labels = np.concatenate([labels, rng.integers(0, 2, n_b)])
    channels = np.concatenate([channels, np.array(["b"] * n_b)])
    mala = channels == "b"
    r = search_thresholds(p, p, labels, channels)
    for veredicto, umbral in (("generado", r["high"]), ("real", r["low"])):
        if umbral is None:
            continue
        pred = np.array([decide(x, x, r["low"], r["high"]) for x in p])
        sel = mala & (pred == veredicto)
        if sel.sum():
            ok = (labels[sel] == 1) if veredicto == "generado" else (labels[sel] == 0)
            assert ok.mean() >= 0.80
