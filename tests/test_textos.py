import itertools
import re

from dflab.app.textos import NOMBRE, TITULO, Hechos, Razon, consejo, razones


def _voz(**kw):
    base = dict(pista="voz", formato="ogg", duracion_s=20.0, ancho=None, alto=None,
                comprimido_tipo_whatsapp=False, calidad_jpeg=None,
                muestreo_hz=16000, exif_camara=None)
    base.update(kw)
    return Hechos(**base)


def _imagen(**kw):
    base = dict(pista="imagen", formato="jpeg", duracion_s=None, ancho=1080, alto=1350,
                comprimido_tipo_whatsapp=False, calidad_jpeg=95,
                muestreo_hz=None, exif_camara=None)
    base.update(kw)
    return Hechos(**base)


def _textos(rs):
    return [r.texto for r in rs]


def test_nombre():
    assert NOMBRE == "DeepHolmes"


def test_primera_razon_ok_con_lo_analizado():
    r = razones(_voz(), "duda", None)[0]
    assert r.tipo == "ok" and "audio de 20 segundos" in r.texto
    r = razones(_imagen(), "duda", None)[0]
    assert r.tipo == "ok" and "una imagen de 1080 × 1350 píxeles" in r.texto


def test_voz_siempre_experimental():
    for v in TITULO:
        rs = razones(_voz(), v, None)
        assert any(r.tipo == "info" and "experimental" in r.texto for r in rs)


def test_whatsapp():
    rs = razones(_voz(comprimido_tipo_whatsapp=True), "duda", None)
    assert any(r.tipo == "aviso" and "WhatsApp" in r.texto for r in rs)


def test_corto():
    rs = razones(_voz(), "duda", "corto")
    assert any("demasiado corto" in r.texto for r in rs)


def test_desacuerdo():
    rs = razones(_imagen(), "duda", "desacuerdo")
    assert any("no coinciden" in r.texto for r in rs)


def test_silencio():
    rs = razones(_voz(), "duda", "silencio")
    assert any(r.tipo == "aviso" and "sin voz audible" in r.texto for r in rs)


def test_sin_veredicto():
    rs = razones(_voz(), "duda", "sin_veredicto")
    assert any(r.tipo == "aviso" and "todavía" in r.texto and "confiable" in r.texto
               for r in rs)


def test_exif_no_prueba():
    rs = razones(_imagen(exif_camara="Canon"), "duda", None)
    exif = [r for r in rs if "Canon" in r.texto]
    assert exif and exif[0].tipo == "info" and "no prueba" in exif[0].texto


def test_imagen_recomprimida():
    for h in (_imagen(calidad_jpeg=70), _imagen(ancho=1000, alto=1600, calidad_jpeg=95)):
        rs = razones(h, "duda", None)
        assert any(r.tipo == "aviso" and "imagen recomprimida" in r.texto for r in rs)
    rs = razones(_imagen(ancho=3000, alto=4000), "duda", None)
    assert not any("recomprimida" in r.texto for r in rs)


def test_sin_jerga():
    prohibidas = ["vos", "tú", "tienes", "puedes", "sabes", "querés", "podés", "tenés",
                  "AUROC", "EER", "logit", "umbral"]
    textos = list(TITULO.values())
    for v in TITULO:
        for p in ("voz", "imagen"):
            textos.append(consejo(p, v))
        for h in (_voz(comprimido_tipo_whatsapp=True), _imagen(exif_camara="Canon", calidad_jpeg=60)):
            for m in (None, "corto", "desacuerdo", "silencio", "sin_veredicto"):
                textos += _textos(razones(h, v, m))
    for t in textos:
        for p in prohibidas:
            assert not re.search(rf"\b{re.escape(p)}\b", t, re.IGNORECASE), (p, t)


def test_consejo_todas_las_combinaciones():
    for p, v in itertools.product(("voz", "imagen"), TITULO):
        assert consejo(p, v).strip()


def test_razon_dataclass():
    assert Razon("ok", "x").tipo == "ok"


def test_exif_largo_se_trunca():
    rs = razones(_imagen(exif_camara="X" * 200), "duda", None)
    t = [r.texto for r in rs if "XXX" in r.texto][0]
    assert "X" * 60 + "…" in t and "X" * 61 not in t


def test_duracion_singular_y_menor_a_uno():
    assert "de 1 segundo" in razones(_voz(duracion_s=1.0), "duda", None)[0].texto
    assert "menos de un segundo" in razones(_voz(duracion_s=0.4), "duda", None)[0].texto


def test_png_pequeno_no_es_recomprimida():
    rs = razones(_imagen(formato="png", ancho=1024, alto=1024, calidad_jpeg=None), "duda", None)
    assert not any("recomprimida" in r.texto for r in rs)


def test_jpeg_recomprimida_calidades():
    for h in (_imagen(ancho=1080, alto=1080, calidad_jpeg=95),
              _imagen(ancho=3000, alto=3000, calidad_jpeg=60)):
        rs = razones(h, "duda", None)
        assert any(r.tipo == "aviso" and "recomprimida" in r.texto for r in rs)


def test_imagen_alargada_avisa_parte_central():
    rs = razones(_imagen(ancho=1080, alto=2400), "duda", None)
    assert any(r.tipo == "info" and "parte central" in r.texto for r in rs)
    rs = razones(_imagen(ancho=1000, alto=1000), "duda", None)
    assert not any("parte central" in r.texto for r in rs)


def test_audio_se_recibe():
    assert razones(_voz(), "duda", None)[0].texto == "Recibimos: un audio de 20 segundos"
