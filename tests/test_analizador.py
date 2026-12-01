import json
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.special import expit, logit

from dflab.app.analizador import Analizador, Resultado

UMBRALES = {
    pista: {"low": 0.3, "high": 0.7, "platt": {n: [1.0, 0.0] for n in nombres}}
    for pista, nombres in {"voz": ("tropa-voice-mini",),
                           "imagen": ("commfor384", "commfor_frontier")}.items()
}


class FalsoVoz:
    """Devuelve fake_score = logit(p), así Platt (a=1, b=0) da exactamente p."""

    def __init__(self, p):
        self.p, self.llamadas = p, 0

    def score(self, wavs):
        self.llamadas += 1
        return np.array([logit(self.p)]), np.array([self.p])


class FalsoImagen:
    def __init__(self, p, bias=0.0):
        self.p, self.bias, self.llamadas = p, bias, 0

    def logits(self, imgs):
        self.llamadas += 1
        return np.array([logit(self.p)], dtype=np.float32)


def _dets(v1=0.9, v2=0.9, i1=0.9, i2=0.9, bias=0.0):
    return {"tropa-voice-mini": FalsoVoz(v1),
            "commfor384": FalsoImagen(i1), "commfor_frontier": FalsoImagen(i2, bias)}


def _wav(ruta: Path, segundos: float, amp: float = 0.3) -> Path:
    n = int(16000 * segundos)
    x = amp * np.sin(2 * np.pi * 440 * np.arange(n) / 16000)
    with wave.open(str(ruta), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return ruta


def _png(ruta: Path) -> Path:
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(ruta)
    return ruta


def _textos(r):
    return " ".join(x.texto for x in r.razones)


def test_audio_corto(tmp_path):
    dets = _dets()
    r = Analizador(UMBRALES, dets).analizar(_wav(tmp_path / "a.wav", 1))
    assert r.veredicto == "duda"
    assert "demasiado corto" in _textos(r)
    assert dets["tropa-voice-mini"].llamadas == 0


def test_audio_silencio(tmp_path):
    dets = _dets()
    r = Analizador(UMBRALES, dets).analizar(_wav(tmp_path / "a.wav", 5, amp=0.0))
    assert r.veredicto == "duda"
    assert "sin voz audible" in _textos(r)
    assert dets["tropa-voice-mini"].llamadas == 0


def test_imagen_generada(tmp_path):
    r = Analizador(UMBRALES, _dets(i1=0.9, i2=0.85)).analizar(_png(tmp_path / "a.png"))
    assert r.veredicto == "generado"
    assert r.titulo == "Parece generado"
    assert r.pista == "imagen" and r.experimental is False


def test_desacuerdo(tmp_path):
    r = Analizador(UMBRALES, _dets(i1=0.9, i2=0.2)).analizar(_png(tmp_path / "a.png"))
    assert r.veredicto == "duda"
    assert "no coinciden" in _textos(r)


def test_veredicto_desactivado(tmp_path):
    umb = {**UMBRALES, "imagen": {**UMBRALES["imagen"], "high": None}}
    r = Analizador(umb, _dets(i1=0.99, i2=0.99)).analizar(_png(tmp_path / "a.png"))
    assert r.veredicto == "duda"


def test_sin_umbrales_no_corre_detectores(tmp_path):
    umb = {"voz": {**UMBRALES["voz"], "low": None, "high": None}, "imagen": UMBRALES["imagen"]}
    dets = _dets()
    r = Analizador(umb, dets).analizar(_wav(tmp_path / "a.wav", 5))
    assert r.veredicto == "duda"
    assert "todavía no podemos" in _textos(r)
    assert dets["tropa-voice-mini"].llamadas == 0


def test_voz_experimental(tmp_path):
    r = Analizador(UMBRALES, _dets(v1=0.9, v2=0.9)).analizar(_wav(tmp_path / "a.wav", 5))
    assert r.experimental is True
    assert r.veredicto == "generado"


def test_voz_un_solo_detector_nunca_hay_desacuerdo(tmp_path):
    for p, esperado in ((0.05, "real"), (0.5, "duda"), (0.95, "generado")):
        r = Analizador(UMBRALES, _dets(v1=p)).analizar(_wav(tmp_path / "a.wav", 5))
        assert r.veredicto == esperado, p
        assert "no coinciden" not in _textos(r)


def test_voz_larga_avisa_que_solo_se_analizan_30_segundos(tmp_path):
    larga = Analizador(UMBRALES, _dets()).analizar(_wav(tmp_path / "l.wav", 40))
    corta = Analizador(UMBRALES, _dets()).analizar(_wav(tmp_path / "c.wav", 10))
    assert "primeros 30 segundos" in _textos(larga)
    assert "primeros 30 segundos" not in _textos(corta)


def test_ventanas_cubren_solo_los_primeros_30_s():
    from dflab.app.analizador import FS, VENTANA, ventanas
    assert len(ventanas(np.zeros(FS * 3))) == 1                 # más corto que una ventana: entero
    v = ventanas(np.zeros(FS * 10))
    assert len(v) == 3 and all(len(w) == VENTANA for w in v)    # empiezan en 0, 2 y 4 s
    v = ventanas(np.arange(FS * 60, dtype=np.float32))
    assert len(v) == 13 and v[-1][-1] < FS * 30                 # nada después de 30 s


def test_voz_promedia_las_probabilidades_de_las_ventanas(tmp_path):
    class PorVentana:
        def score(self, wavs):
            ps = np.linspace(0.1, 0.9, len(wavs))               # media 0,5 → duda
            return logit(ps), ps
    r = Analizador(UMBRALES, {"tropa-voice-mini": PorVentana()}).analizar(_wav(tmp_path / "a.wav", 12))
    assert r.veredicto == "duda"


def test_imagen_real(tmp_path):
    r = Analizador(UMBRALES, _dets(i1=0.1, i2=0.2)).analizar(_png(tmp_path / "a.png"))
    assert r.veredicto == "real" and r.titulo == "Parece real"


def test_imagen_puntaje_es_logit_crudo_sin_sesgo(tmp_path):
    # eval_image guardó fake_score = logit crudo (sin `bias`); Platt se ajustó sobre eso.
    dets = _dets(i1=0.9, i2=0.9, bias=-5.0)
    visto = []
    import dflab.app.analizador as m
    original = m.platt
    m.platt = lambda s, ab: (visto.append(float(np.asarray(s)[0])), original(s, ab))[1]
    try:
        Analizador(UMBRALES, dets).analizar(_png(tmp_path / "a.png"))
    finally:
        m.platt = original
    assert visto == pytest.approx([float(logit(0.9))] * 2, rel=1e-5)


def test_voz_puntaje_es_fake_score_de_score(tmp_path):
    # eval_audio guardó fake_score = primer valor de OnnxDetector.score
    dets = _dets(v1=0.8, v2=0.8)
    visto = []
    import dflab.app.analizador as m
    original = m.platt
    m.platt = lambda s, ab: (visto.append(float(np.asarray(s)[0])), original(s, ab))[1]
    try:
        Analizador(UMBRALES, dets).analizar(_wav(tmp_path / "a.wav", 5))
    finally:
        m.platt = original
    assert visto == pytest.approx([float(logit(0.8))])


def test_a_dict_serializable_sin_rutas(tmp_path):
    ruta = _png(tmp_path / "secreto.png")
    r = Analizador(UMBRALES, _dets()).analizar(ruta)
    d = r.a_dict()
    s = json.dumps(d)
    assert "secreto" not in s and str(tmp_path) not in s
    assert set(d) == {"veredicto", "titulo", "pista", "experimental", "razones",
                      "consejo", "segundos"}
    assert all(set(x) == {"tipo", "texto"} for x in d["razones"])
    assert isinstance(r, Resultado) and d["segundos"] >= 0


@pytest.mark.lento
def test_humo_modelos_reales():
    raiz = Path(__file__).resolve().parents[1]
    wav = sorted((raiz / "data/hispaspoof/detection/extracted/test").glob("*.wav"))[0]
    img = sorted((raiz / "data/images/commfor").rglob("*.png"))[0]
    umbrales = json.loads((raiz / "config/umbrales.json").read_text())
    t0 = time.time()
    a = Analizador(umbrales)
    carga = time.time() - t0
    for ruta in (wav, img):
        t1 = time.time()
        r = a.analizar(ruta)
        print(f"{ruta.name}: {r.veredicto} en {time.time() - t1:.1f}s")
        assert r.veredicto in ("real", "duda", "generado")
        json.dumps(r.a_dict())
    print(f"carga de modelos: {carga:.1f}s")
    assert time.time() - t0 < 30


def test_no_carga_detectores_de_pista_sin_umbrales(monkeypatch):
    import dflab.app.analizador as m
    cargadas = []
    monkeypatch.setattr(m, "_cargar_pista", lambda pista: cargadas.append(pista) or {})
    umb = {"voz": {**UMBRALES["voz"], "low": None, "high": None}, "imagen": UMBRALES["imagen"]}
    Analizador(umb)
    assert cargadas == ["imagen"]
