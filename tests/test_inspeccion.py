import struct
import subprocess
import zlib

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from dflab.app.inspeccion import (
    ArchivoNoSoportado,
    cargar_audio,
    cargar_imagen,
    inspeccionar,
)
from dflab.channels import _ffmpeg_path


def _tono(ruta, dur, ar, *codec):
    subprocess.run(
        [_ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}:sample_rate={ar}",
         "-ac", "1", *codec, str(ruta)],
        check=True,
    )
    return ruta


def _imagen(tmp_path, nombre, **kw):
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
    ruta = tmp_path / nombre
    Image.fromarray(arr).save(ruta, **kw)
    return ruta


def test_ogg_opus_whatsapp(tmp_path):
    ruta = _tono(tmp_path / "a.ogg", 5, 16000, "-c:a", "libopus")
    h = inspeccionar(ruta)
    assert h.pista == "voz"
    assert h.formato == "ogg/opus"
    assert h.comprimido_tipo_whatsapp is True
    assert h.duracion_s == pytest.approx(5, abs=0.3)


def test_wav_limpio(tmp_path):
    ruta = _tono(tmp_path / "a.wav", 2, 44100)
    h = inspeccionar(ruta)
    assert h.pista == "voz"
    assert h.comprimido_tipo_whatsapp is False
    assert h.muestreo_hz == 44100
    x = cargar_audio(ruta)
    assert x.dtype == np.float32 and x.ndim == 1
    assert abs(len(x) - 32000) < 400


def test_cargar_audio_llega_hasta_30_s(tmp_path):
    # El analizador promedia ventanas de los primeros 30 s: el cargador no puede cortar antes.
    ruta = _tono(tmp_path / "largo.wav", 40, 16000)
    x = cargar_audio(ruta)
    assert abs(len(x) - 30 * 16000) < 400


def test_amr_8k(tmp_path):
    ruta = _tono(tmp_path / "a.amr", 2, 8000, "-c:a", "libopencore_amrnb")
    assert inspeccionar(ruta).comprimido_tipo_whatsapp is True


def test_jpeg_calidad(tmp_path):
    assert 40 <= inspeccionar(_imagen(tmp_path, "a.jpg", quality=50)).calidad_jpeg <= 60
    assert inspeccionar(_imagen(tmp_path, "b.jpg", quality=95)).calidad_jpeg >= 90


def test_png(tmp_path):
    h = inspeccionar(_imagen(tmp_path, "a.png"))
    assert h.pista == "imagen" and h.formato == "png"
    assert h.calidad_jpeg is None
    assert (h.ancho, h.alto) == (128, 96)
    assert cargar_imagen(tmp_path / "a.png").mode == "RGB"


def test_extension_falsa(tmp_path):
    ruta = tmp_path / "x.jpg"
    ruta.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n")
    with pytest.raises(ArchivoNoSoportado):
        inspeccionar(ruta)


def test_vacio(tmp_path):
    ruta = tmp_path / "x.wav"
    ruta.write_bytes(b"")
    with pytest.raises(ArchivoNoSoportado):
        inspeccionar(ruta)


def test_nombre_con_guion(tmp_path):
    ruta = _tono(tmp_path / "-a:b.wav", 1, 16000)
    assert inspeccionar(ruta).pista == "voz"
    assert len(cargar_audio(ruta)) > 15000


def test_video_rechazado(tmp_path):
    ruta = tmp_path / "v.mp4"
    subprocess.run(
        [_ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=red:s=64x64:d=1",
         "-f", "lavfi", "-i", "sine=duration=1", "-shortest", str(ruta)],
        check=True,
    )
    with pytest.raises(ArchivoNoSoportado, match="video"):
        inspeccionar(ruta)


def _chunk(tipo, datos):
    c = tipo + datos
    return struct.pack(">I", len(datos)) + c + struct.pack(">I", zlib.crc32(c))


def test_bomba(tmp_path):
    ruta = tmp_path / "bomba.png"
    ruta.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 30000, 30000, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(b"\x00" * 16))
        + _chunk(b"IEND", b"")
    )
    with pytest.raises(ArchivoNoSoportado):
        inspeccionar(ruta)
    with pytest.raises(ArchivoNoSoportado):
        cargar_imagen(ruta)


def test_texto_plano_no_es_video(tmp_path):
    ruta = tmp_path / "x.txt"
    ruta.write_text("linea de texto sin acentos\n" * 3000)
    with pytest.raises(ArchivoNoSoportado) as e:
        inspeccionar(ruta)
    assert "video" not in e.value.args[0].lower()


def test_gif_no_es_video(tmp_path):
    ruta = tmp_path / "a.gif"
    Image.new("P", (8, 8)).save(ruta)
    with pytest.raises(ArchivoNoSoportado) as e:
        inspeccionar(ruta)
    assert "video" not in e.value.args[0].lower()


@pytest.mark.parametrize("nombre,contenido", [
    ("lista.ffconcat", "ffconcat version 1.0\nfile vecino.wav\n"),
    ("lista.m3u8", "#EXTM3U\n#EXT-X-TARGETDURATION:3\n#EXTINF:3,\nvecino.mp3\n#EXT-X-ENDLIST\n"),
])
def test_listas_que_apuntan_a_otro_archivo(tmp_path, nombre, contenido):
    _tono(tmp_path / "vecino.wav", 3, 16000)
    _tono(tmp_path / "vecino.mp3", 3, 16000)
    ruta = tmp_path / nombre
    ruta.write_text(contenido)
    with pytest.raises(ArchivoNoSoportado):
        inspeccionar(ruta)
    with pytest.raises(ArchivoNoSoportado):
        cargar_audio(ruta)


def test_png_no_decodifica_en_inspeccion(tmp_path, monkeypatch):
    ruta = _imagen(tmp_path, "a.png")
    llamadas = []
    original = PngImagePlugin.PngImageFile.load

    def _registra(self):
        llamadas.append(1)
        return original(self)

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", _registra)
    assert inspeccionar(ruta).formato == "png"
    assert llamadas == []


def test_rechazos_baratos_y_caros(tmp_path, monkeypatch):
    vacio = tmp_path / "v"
    vacio.write_bytes(b"")
    with pytest.raises(ArchivoNoSoportado) as e:
        inspeccionar(vacio)
    assert e.value.barato is True
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-1.4 hola")
    with pytest.raises(ArchivoNoSoportado) as e:
        inspeccionar(pdf)
    assert e.value.barato is True

    def tarda(*a, **k):
        raise subprocess.TimeoutExpired("ffprobe", 30)

    monkeypatch.setattr(subprocess, "run", tarda)
    with pytest.raises(ArchivoNoSoportado) as e:
        inspeccionar(pdf)
    assert e.value.barato is False
    assert ArchivoNoSoportado("x").barato is False


def test_cargar_audio_m4a_aac(tmp_path):
    ruta = _tono(tmp_path / "a.m4a", 2, 44100, "-c:a", "aac")
    x = cargar_audio(ruta)
    assert len(x) > 15000
