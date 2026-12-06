"""Inspección y decodificación de lo que sube la persona.

El archivo es entrada no confiable: el tipo se decide por los bytes (nunca por
la extensión), ffmpeg/ffprobe se llaman sin shell y con tiempo límite, y las
imágenes se descartan por tamaño declarado antes de decodificar un solo píxel.
"""
import json
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

from dflab.app.textos import Hechos
from dflab.channels import _ffmpeg_path

MAX_PIXELES = 50_000_000
TIEMPO_LIMITE_S = 30
SEGUNDOS_MAX = 30  # tope de decodificación; igual a analizador.MAX_SEGUNDOS (ventanas de los primeros 30 s)

Image.MAX_IMAGE_PIXELS = MAX_PIXELES

try:  # HEIC solo si la biblioteca está instalada
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
    _HEIC = True
except Exception:
    _HEIC = False

_NO_SOPORTADO = (
    "No pudimos reconocer este archivo. Suba un audio (WAV, MP3, OGG, "
    "M4A, WebM o AMR) o una imagen (JPEG, PNG o WebP)."
)

# Formatos de contenedor que acepta ffprobe -> etiqueta base
_CONTENEDORES = {
    "wav": "wav",
    "mp3": "mp3",
    "ogg": "ogg",
    "amr": "amr",
    "aac": "aac",
    "matroska,webm": "webm",
}
_MP4 = "mov,mp4,m4a,3gp,3g2,mj2"
# Nombre de demuxer que se fija con -f para cada format_name de ffprobe
_DEMUXER = {
    "wav": "wav", "mp3": "mp3", "ogg": "ogg", "amr": "amr", "aac": "aac",
    "matroska,webm": "matroska", _MP4: "mov",
}
# Solo estos demuxers pueden abrir el archivo (evita concat, hls, etc.)
_FORMAT_WHITELIST = "wav,mp3,ogg,amr,aac,mov,matroska,webm"
# Contenedores que pueden llevar video de verdad
_CON_VIDEO = ("matroska,webm", _MP4)

# Tabla de cuantización de luminancia estándar (IJG, calidad 50), orden natural
_LUMA_STD = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
]


class ArchivoNoSoportado(Exception):
    """El mensaje para la persona va en `.args[0]`.

    `barato` es verdadero solo si se rechazó sin decodificar nada (cabecera, tipo, tamaño
    declarado); entonces el servidor no cuenta el intento contra la cuota por hora.
    """

    def __init__(self, *args, barato: bool = False):
        super().__init__(*args)
        self.barato = barato


def _ruta_ffprobe() -> str:
    junto = Path(_ffmpeg_path()).with_name("ffprobe")
    if junto.exists():
        return str(junto)
    found = shutil.which("ffprobe")
    if not found:
        raise RuntimeError("No se encontró ffprobe")
    return found


def _ejecutar(cmd: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd, capture_output=True, timeout=TIEMPO_LIMITE_S, stdin=subprocess.DEVNULL
        )
    except subprocess.TimeoutExpired:
        raise ArchivoNoSoportado("El archivo tardó demasiado en leerse.") from None


def _tipo_imagen(cabecera: bytes) -> str | None:
    if cabecera.startswith(b"\xff\xd8\xff"):
        return "imagen"
    if cabecera.startswith(b"\x89PNG\r\n\x1a\n"):
        return "imagen"
    if cabecera[:4] == b"RIFF" and cabecera[8:12] == b"WEBP":
        return "imagen"
    if cabecera[4:8] == b"ftyp" and cabecera[8:12] in (b"heic", b"heix", b"mif1", b"heim", b"heis"):
        return "heic"
    return None


def _abrir_imagen(ruta: Path) -> Image.Image:
    # catch_warnings no es seguro entre hilos: la guarda real es la comprobación
    # explícita de ancho*alto más abajo (y el límite de Pillow, que lanza error).
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            im = Image.open(ruta)
        ancho, alto = im.size
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ArchivoNoSoportado("La imagen es demasiado grande para analizarla.", barato=True) from None
    except Exception:
        raise ArchivoNoSoportado(_NO_SOPORTADO, barato=True) from None
    if ancho * alto > MAX_PIXELES:
        raise ArchivoNoSoportado("La imagen es demasiado grande para analizarla.", barato=True)
    return im


def _calidad_jpeg(im: Image.Image) -> int | None:
    tablas = getattr(im, "quantization", None)
    if not tablas or 0 not in tablas or len(tablas[0]) != 64:
        return None
    tabla = list(tablas[0])
    mejor, mejor_err = None, None
    for q in range(1, 101):
        escala = 5000 / q if q < 50 else 200 - 2 * q
        ref = [min(255, max(1, (v * escala + 50) // 100)) for v in _LUMA_STD]
        err = sum(abs(a - b) for a, b in zip(tabla, ref))
        if mejor_err is None or err < mejor_err:
            mejor, mejor_err = q, err
    return mejor


def _exif_camara(im: Image.Image) -> str | None:
    # Solo JPEG/WebP; en PNG getexif() decodificaría toda la imagen.
    if im.format not in ("JPEG", "MPO", "WEBP"):
        return None
    try:
        exif = im.getexif()
    except Exception:
        return None
    marca = str(exif.get(0x010F) or "").strip().strip("\x00")
    modelo = str(exif.get(0x0110) or "").strip().strip("\x00")
    texto = f"{marca} {modelo}".strip()
    return texto or None


def _inspeccionar_imagen(ruta: Path) -> Hechos:
    with _abrir_imagen(ruta) as im:
        return _hechos_imagen(im)


def _hechos_imagen(im: Image.Image) -> Hechos:
    formato = (im.format or "").lower()
    if formato not in ("jpeg", "png", "webp", "heif", "heic"):
        raise ArchivoNoSoportado(_NO_SOPORTADO, barato=True)
    return Hechos(
        pista="imagen",
        formato=formato,
        duracion_s=None,
        ancho=im.size[0],
        alto=im.size[1],
        comprimido_tipo_whatsapp=False,
        calidad_jpeg=_calidad_jpeg(im) if formato == "jpeg" else None,
        muestreo_hz=None,
        exif_camara=_exif_camara(im),
    )


def _sondear(ruta: Path) -> tuple[dict, str]:
    """ffprobe fijado a los demuxers permitidos. Devuelve (info, format_name)."""
    proc = _ejecutar([
        _ruta_ffprobe(), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", "-protocol_whitelist", "file",
        "-format_whitelist", _FORMAT_WHITELIST, "-i", f"file:{ruta}",
    ])
    if proc.returncode != 0:
        raise ArchivoNoSoportado(_NO_SOPORTADO, barato=True)
    try:
        info = json.loads(proc.stdout)
    except ValueError:
        raise ArchivoNoSoportado(_NO_SOPORTADO, barato=True) from None
    nombre = info.get("format", {}).get("format_name", "")
    if nombre not in _DEMUXER:
        raise ArchivoNoSoportado(_NO_SOPORTADO, barato=True)
    return info, nombre


def _inspeccionar_audio(ruta: Path) -> Hechos:
    info, nombre = _sondear(ruta)
    streams = info.get("streams", [])
    if nombre in _CON_VIDEO and any(
        s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
        for s in streams
    ):
        raise ArchivoNoSoportado("Por ahora no analizamos videos. Suba solo el audio o una imagen.", barato=True)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio is None:
        raise ArchivoNoSoportado(_NO_SOPORTADO, barato=True)
    codec = audio.get("codec_name", "")
    if nombre == _MP4:
        formato = f"m4a/{codec}"
    elif nombre == "ogg":
        formato = f"ogg/{codec}"
    else:
        formato = _CONTENEDORES[nombre]
    try:
        muestreo = int(audio.get("sample_rate") or 0) or None
    except ValueError:
        muestreo = None
    try:
        duracion = float(info.get("format", {}).get("duration") or audio.get("duration"))
    except (TypeError, ValueError):
        duracion = None
    comprimido = (
        codec in ("opus", "amr_nb", "amr_wb")
        or (muestreo is not None and muestreo <= 8000)
    )
    return Hechos(
        pista="voz",
        formato=formato,
        duracion_s=duracion,
        ancho=None,
        alto=None,
        comprimido_tipo_whatsapp=comprimido,
        calidad_jpeg=None,
        muestreo_hz=muestreo,
        exif_camara=None,
    )


def _cabecera(ruta: Path) -> bytes:
    try:
        with open(ruta, "rb") as f:
            return f.read(32)
    except OSError:
        raise ArchivoNoSoportado("No se pudo leer el archivo.") from None


def inspeccionar(ruta: Path) -> Hechos:
    ruta = Path(ruta)
    cab = _cabecera(ruta)
    if not cab:
        raise ArchivoNoSoportado("El archivo está vacío.", barato=True)
    tipo = _tipo_imagen(cab)
    if tipo == "heic" and not _HEIC:
        raise ArchivoNoSoportado("Por ahora no se admiten imágenes HEIC. Suba un JPEG o PNG.", barato=True)
    if tipo:
        return _inspeccionar_imagen(ruta)
    return _inspeccionar_audio(ruta)


def cargar_audio(ruta: Path) -> np.ndarray:
    # No se confía en quien llama: se vuelve a sondear y se fija el demuxer.
    _, nombre = _sondear(Path(ruta))
    demuxer = _DEMUXER[nombre]
    # -enable_drefs es opción del demuxer mov; en otros daría error
    extra = ["-enable_drefs", "0"] if demuxer == "mov" else []
    proc = _ejecutar([
        _ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-protocol_whitelist", "file", "-format_whitelist", _FORMAT_WHITELIST,
        *extra, "-f", demuxer, "-i", f"file:{Path(ruta)}",
        "-t", str(SEGUNDOS_MAX), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
    ])
    if proc.returncode != 0 or not proc.stdout:
        raise ArchivoNoSoportado("No se pudo leer el audio de este archivo.")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def cargar_imagen(ruta: Path) -> Image.Image:
    with _abrir_imagen(Path(ruta)) as im:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                im.load()
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise ArchivoNoSoportado("La imagen es demasiado grande para analizarla.") from None
        except Exception:
            raise ArchivoNoSoportado("No se pudo leer la imagen.") from None
        return im.convert("RGB")
