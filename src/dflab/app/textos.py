"""Textos para el público: títulos, razones y consejos de cada resultado.

Español neutro, trato de usted, sin jerga técnica. Nunca se afirma como hecho:
se dice "parece".
"""
from dataclasses import dataclass
from typing import Literal

NOMBRE = "DeepHolmes"

TITULO = {
    "real": "Parece real",
    "duda": "No se puede saber",
    "generado": "Parece generado",
}


@dataclass
class Razon:
    tipo: Literal["ok", "aviso", "info"]
    texto: str


@dataclass
class Hechos:
    pista: Literal["voz", "imagen"]
    formato: str
    duracion_s: float | None
    ancho: int | None
    alto: int | None
    comprimido_tipo_whatsapp: bool
    calidad_jpeg: int | None
    muestreo_hz: int | None
    exif_camara: str | None


def _corto(texto: str, maximo: int = 60) -> str:
    return texto if len(texto) <= maximo else texto[:maximo] + "…"


def _analizado(h: Hechos) -> str:
    if h.pista == "voz":
        if h.duracion_s is not None:
            n = round(h.duracion_s)
            if h.duracion_s < 1:
                dur = "menos de un segundo"
            elif n == 1:
                dur = "1 segundo"
            else:
                dur = f"{n} segundos"
            return f"Recibimos: un audio de {dur}"
        return "Recibimos: un audio"
    if h.ancho and h.alto:
        return f"Analizamos: una imagen de {h.ancho} × {h.alto} píxeles"
    return "Analizamos: una imagen"


def _recomprimida(h: Hechos) -> bool:
    """Solo con evidencia de JPEG: un PNG pequeño puede ser original de un generador."""
    if h.formato != "jpeg":
        return False
    if h.calidad_jpeg is not None and h.calidad_jpeg < 85:
        return True
    return bool(h.ancho and h.alto and max(h.ancho, h.alto) <= 1600)


def _alargada(h: Hechos) -> bool:
    if not (h.ancho and h.alto):
        return False
    return max(h.ancho, h.alto) / min(h.ancho, h.alto) > 1.5


_MOTIVOS = {
    "corto": Razon(
        "aviso",
        "El audio es demasiado corto para dar una respuesta confiable. "
        "Con una grabación más larga el resultado sería más seguro.",
    ),
    "desacuerdo": Razon(
        "aviso",
        "Las distintas partes del análisis no coinciden entre sí, "
        "así que preferimos no inclinarnos hacia ningún lado.",
    ),
    "silencio": Razon(
        "aviso",
        "El archivo parece estar sin voz audible (solo silencio o ruido), "
        "así que no hay nada que analizar.",
    ),
    "sin_veredicto": Razon(
        "aviso",
        "Para este tipo de archivo todavía no podemos dar una respuesta confiable: "
        "en nuestras pruebas el detector no fue lo bastante confiable.",
    ),
}


def razones(h: Hechos, veredicto: str, motivo: str | None) -> list[Razon]:
    out = [Razon("ok", _analizado(h))]
    if h.pista == "voz":
        out.append(Razon(
            "info",
            "Esta función es experimental: la probamos con voces de programas de código "
            "abierto y con audios de lectura, no con clonación de voz moderna ni con "
            "audios de redes. Las voces de generadores muy nuevos pueden pasar por reales.",
        ))
        if h.duracion_s is not None and h.duracion_s > 30.1:
            out.append(Razon(
                "info",
                "Analizamos solo los primeros 30 segundos del audio. "
                "Si lo importante viene después, recórtelo y súbalo de nuevo.",
            ))
        if h.comprimido_tipo_whatsapp:
            out.append(Razon(
                "aviso",
                "El audio parece comprimido, como el que envía WhatsApp o una llamada. "
                "Con este tipo de audio los resultados son menos confiables.",
            ))
    else:
        if _recomprimida(h):
            out.append(Razon(
                "aviso",
                "Es una imagen recomprimida (tipo redes o WhatsApp), "
                "lo que borra pistas y vuelve el análisis menos seguro.",
            ))
        if _alargada(h):
            out.append(Razon(
                "info",
                "Revisamos la parte central de la imagen; si lo importante está arriba "
                "o abajo, recorte la imagen y súbala de nuevo.",
            ))
        if h.exif_camara:
            out.append(Razon(
                "info",
                f"La imagen declara haber sido tomada con una cámara ({_corto(h.exif_camara)}). "
                "Eso no prueba que sea real: esos datos se pueden copiar o inventar.",
            ))
    if motivo in _MOTIVOS:
        out.append(_MOTIVOS[motivo])
    return out


_CONSEJOS = {
    ("voz", "real"): (
        "Aunque parezca real, no tome decisiones importantes solo por un audio. "
        "Si le piden dinero o datos, llame a la persona por otro medio y "
        "hágale una pregunta que solo ella sabría responder."
    ),
    ("voz", "duda"): (
        "No podemos confirmar si es auténtico. Llame a la persona por otro medio "
        "(una llamada normal, por ejemplo) y pregúntele algo que solo ella sabría. "
        "No envíe dinero ni datos hasta confirmarlo."
    ),
    ("voz", "generado"): (
        "Desconfíe de este audio. Llame a la persona por otro medio, pregúntele algo "
        "que solo ella sabría y no envíe dinero ni datos. Si es una estafa, no lo reenvíe."
    ),
    ("imagen", "real"): (
        "Aunque parezca real, conviene confirmar de dónde viene. Pida el archivo "
        "original a quien se la envió y busque la imagen en internet "
        "(por ejemplo, con una búsqueda inversa de imágenes) para ver si aparece en otros sitios."
    ),
    ("imagen", "duda"): (
        "No podemos confirmar si es auténtica. Pida el archivo original a quien se la "
        "envió y busque la imagen en internet con una búsqueda inversa de imágenes "
        "para ver dónde más aparece."
    ),
    ("imagen", "generado"): (
        "Desconfíe de esta imagen. Pida el archivo original, busque la imagen en "
        "internet con una búsqueda inversa y no la comparta hasta confirmar su origen."
    ),
}


def consejo(pista: str, veredicto: str) -> str:
    return _CONSEJOS[(pista, veredicto)]
