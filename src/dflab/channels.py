"""Simulador de canal de audio: códecs, pérdida de paquetes y ruido.

Convención: audio = numpy float32 mono en [-1, 1] a SR = 16 kHz.

Gramática de `apply_chain` (sin espacios significativos alrededor de los
separadores):

    spec   := paso ( "+" paso )*
    paso   := NOMBRE | NOMBRE "=" VALOR | NOMBRE ":" param ( "," param )*
    param  := CLAVE "=" VALOR

    - NOMBRE: un códec de CHANNELS o una degradación: loss, noise, peak.
    - "NOMBRE=VALOR" es atajo del parámetro principal del paso:
        amr_nb=7400 (bitrate), opus_voice=12000 (bitrate),
        loss=5 (pct), noise=15 (snr), peak=-3 (dbfs).
    - "NOMBRE:k=v,k=v" fija parámetros por nombre. Parámetros válidos:
        amr_nb, opus_voice: bitrate (bps)
        loss : pct (0-100), frame_ms, burst (true/false)
        noise: snr (dB), kind (white|pink)
        peak : dbfs
      El resto de códecs no tienen parámetros.
    - Los valores son número, true/false o texto (kind). Una clave repetida
      o desconocida es error.

Ejemplos: "amr_nb", "opus_voice:bitrate=12000+loss=5",
"g711_ulaw+noise:snr=15,kind=pink", "loss:pct=10,burst=true+peak=-1".
Los pasos se aplican en el orden escrito; cada degradación usa la semilla
`seed + índice_del_paso`, así que spec y semilla fijan la salida.

CLI: python -m dflab.channels entrada.wav salida.wav "amr_nb+loss=5"

Nota: los códecs con retardo propio (mp3, aac) se recortan o rellenan con
ceros al final para conservar la longitud, sin compensar el retardo.
"""
from __future__ import annotations

import inspect
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
Audio = np.ndarray


def _ffmpeg_path() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import static_ffmpeg  # type: ignore

        static_ffmpeg.add_paths()
        found = shutil.which("ffmpeg")
        if found:
            return found
    except ImportError:
        pass
    raise RuntimeError("ffmpeg no encontrado: ni en PATH ni en static_ffmpeg")


def _fit(y: Audio, n: int) -> Audio:
    """Recorta o rellena con ceros al final hasta n muestras."""
    y = y[:n]
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y.astype(np.float32)


def _ffmpeg(args: list[str], stdin: bytes | None = None) -> bytes:
    cmd = [_ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", *args]
    proc = subprocess.run(cmd, input=stdin, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()[-500:]
        raise RuntimeError(f"ffmpeg falló ({proc.returncode}): {err}")
    return proc.stdout


def _roundtrip(x: Audio, ext: str, enc_args: list[str]) -> Audio:
    """Codifica con ffmpeg a un archivo temporal y decodifica a 16 kHz."""
    x = np.asarray(x, dtype=np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / f"coded.{ext}")
        _ffmpeg(["-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                 *enc_args, path], stdin=x.tobytes())
        raw = _ffmpeg(["-i", path, "-ar", str(SR), "-ac", "1",
                       "-f", "f32le", "-"])
    y = np.frombuffer(raw, dtype=np.float32)
    return _fit(np.clip(y, -1.0, 1.0), len(x))


# --- códecs -----------------------------------------------------------------

def clean(x: Audio) -> Audio:
    return x


def g711_ulaw(x: Audio) -> Audio:
    return _roundtrip(x, "wav", ["-ar", "8000", "-c:a", "pcm_mulaw"])


def g711_alaw(x: Audio) -> Audio:
    return _roundtrip(x, "wav", ["-ar", "8000", "-c:a", "pcm_alaw"])


_AMR_NB_BITRATES = (4750, 5150, 5900, 6700, 7400, 7950, 10200, 12200)


def amr_nb(x: Audio, bitrate: int = 12200) -> Audio:
    if int(bitrate) not in _AMR_NB_BITRATES:
        raise ValueError(f"bitrate AMR-NB inválido: {bitrate}; "
                         f"válidos: {_AMR_NB_BITRATES}")
    return _roundtrip(x, "amr", ["-ar", "8000", "-c:a", "libopencore_amrnb",
                                 "-b:a", str(int(bitrate))])


def g722(x: Audio) -> Audio:
    return _roundtrip(x, "wav", ["-c:a", "g722", "-b:a", "64k"])


def opus_voice(x: Audio, bitrate: int = 24000) -> Audio:
    return _roundtrip(x, "ogg", ["-c:a", "libopus", "-application", "voip",
                                 "-b:a", str(int(bitrate))])


def mp3_64k(x: Audio) -> Audio:
    return _roundtrip(x, "mp3", ["-c:a", "libmp3lame", "-b:a", "64k"])


def aac_128k(x: Audio) -> Audio:
    return _roundtrip(x, "m4a", ["-c:a", "aac", "-b:a", "128k"])


def resample_8k(x: Audio) -> Audio:
    y = resample_poly(np.asarray(x, dtype=np.float64), 1, 2)
    y = resample_poly(y, 2, 1)
    return _fit(y, len(x))


CHANNELS: dict[str, Callable[..., Audio]] = {
    "clean": clean,
    "g711_ulaw": g711_ulaw,
    "g711_alaw": g711_alaw,
    "amr_nb": amr_nb,
    "g722": g722,
    "opus_voice": opus_voice,
    "mp3_64k": mp3_64k,
    "aac_128k": aac_128k,
    "resample_8k": resample_8k,
}


def list_channels() -> list[str]:
    return sorted(CHANNELS)


# --- degradaciones ----------------------------------------------------------

def packet_loss(x: Audio, loss_pct: float, frame_ms: float = 20,
                burst: bool = False, seed: int = 0) -> Audio:
    """Pone a cero tramos de frame_ms. Con burst=True usa Gilbert-Elliott:
    estado malo = pérdida; p(malo->bueno)=0.3 y p(bueno->malo) elegida para
    que la pérdida media sea loss_pct."""
    if not 0 <= loss_pct <= 100:
        raise ValueError(f"loss_pct fuera de [0, 100]: {loss_pct}")
    if frame_ms <= 0:
        raise ValueError(f"frame_ms debe ser > 0: {frame_ms}")
    x = np.asarray(x, dtype=np.float32)
    frame = max(1, int(round(SR * frame_ms / 1000)))
    n_frames = -(-len(x) // frame)
    rng = np.random.default_rng(seed)
    p = loss_pct / 100
    if not burst:
        lost = rng.random(n_frames) < p
    elif p >= 1:
        lost = np.ones(n_frames, dtype=bool)
    else:
        p_bg = 0.3
        p_gb = min(1.0, p * p_bg / (1 - p))
        u = rng.random(n_frames)
        lost = np.zeros(n_frames, dtype=bool)
        bad = rng.random() < p  # arranque en la distribución estacionaria
        for i in range(n_frames):
            bad = (u[i] >= p_bg) if bad else (u[i] < p_gb)
            lost[i] = bad
    mask = np.repeat(~lost, frame)[: len(x)]
    return (x * mask).astype(np.float32)


def _pink_noise(n: int, rng: np.random.Generator) -> Audio:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1] if n > 1 else 1.0
    return np.fft.irfft(spec / np.sqrt(f), n)


def add_noise(x: Audio, snr_db: float, kind: str = "white",
              seed: int = 0) -> Audio:
    if kind not in ("white", "pink"):
        raise ValueError(f"kind debe ser 'white' o 'pink': {kind!r}")
    x = np.asarray(x, dtype=np.float32)
    p_sig = float(np.mean(x.astype(np.float64) ** 2))
    if p_sig == 0.0:
        return x
    rng = np.random.default_rng(seed)
    noise = (rng.standard_normal(len(x)) if kind == "white"
             else _pink_noise(len(x), rng))
    noise -= noise.mean()
    noise *= np.sqrt(p_sig / 10 ** (snr_db / 10) / np.mean(noise ** 2))
    return (x + noise).astype(np.float32)


def normalize_peak(x: Audio, dbfs: float = -3.0) -> Audio:
    x = np.asarray(x, dtype=np.float32)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak == 0.0:
        return x
    return (x * (10 ** (dbfs / 20) / peak)).astype(np.float32)


# --- composición ------------------------------------------------------------

def _bool(v: str) -> bool:
    if v.lower() in ("true", "1"):
        return True
    if v.lower() in ("false", "0"):
        return False
    raise ValueError(f"booleano inválido: {v!r}")


# nombre -> (función, parámetro principal, {clave de spec: (arg, conversor)})
_DEGRADATIONS: dict[str, tuple[Callable[..., Audio], str, dict]] = {
    "loss": (packet_loss, "pct", {"pct": ("loss_pct", float),
                                   "frame_ms": ("frame_ms", float),
                                   "burst": ("burst", _bool)}),
    "noise": (add_noise, "snr", {"snr": ("snr_db", float),
                                  "kind": ("kind", str)}),
    "peak": (normalize_peak, "dbfs", {"dbfs": ("dbfs", float)}),
}
_CODEC_PARAMS: dict[str, tuple[str, dict]] = {
    "amr_nb": ("bitrate", {"bitrate": ("bitrate", int)}),
    "opus_voice": ("bitrate", {"bitrate": ("bitrate", int)}),
}


def _convert(step: str, key: str, value: str, schema: dict):
    if key not in schema:
        raise ValueError(f"paso {step!r}: parámetro desconocido {key!r}; "
                         f"válidos: {sorted(schema) or 'ninguno'}")
    arg, conv = schema[key]
    try:
        return arg, conv(value)
    except ValueError as e:
        raise ValueError(f"paso {step!r}: valor inválido para {key}: "
                         f"{value!r} ({e})") from None


def _parse_step(text: str) -> tuple[str, dict]:
    text = text.strip()
    if not text:
        raise ValueError("spec inválido: paso vacío")
    if ":" in text:
        name, _, rest = text.partition(":")
        pairs = rest.split(",")
    elif "=" in text:
        name, _, val = text.partition("=")
        pairs = None
    else:
        name, pairs = text, []
    name = name.strip()
    if name in _DEGRADATIONS:
        primary, schema = _DEGRADATIONS[name][1], _DEGRADATIONS[name][2]
    elif name in CHANNELS:
        primary, schema = _CODEC_PARAMS.get(name, (None, {}))
    else:
        raise ValueError(f"paso desconocido {name!r}; válidos: "
                         f"{list_channels() + sorted(_DEGRADATIONS)}")
    if pairs is None:
        if primary is None:
            raise ValueError(f"paso {name!r} no admite parámetros")
        pairs = [f"{primary}={val}"]
    kwargs: dict = {}
    for pair in pairs:
        key, eq, value = pair.partition("=")
        if not eq or not key.strip():
            raise ValueError(f"paso {name!r}: se esperaba clave=valor, "
                             f"recibí {pair!r}")
        arg, v = _convert(name, key.strip(), value.strip(), schema)
        if arg in kwargs:
            raise ValueError(f"paso {name!r}: parámetro repetido {key!r}")
        kwargs[arg] = v
    return name, kwargs


def apply_chain(x: Audio, spec: str, seed: int = 0) -> Audio:
    steps = [_parse_step(s) for s in spec.split("+")]  # valida todo primero
    y = np.asarray(x, dtype=np.float32)
    for i, (name, kwargs) in enumerate(steps):
        if name in _DEGRADATIONS:
            func = _DEGRADATIONS[name][0]
            if name != "peak":
                kwargs["seed"] = seed + i
            try:
                inspect.signature(func).bind(y, **kwargs)
            except TypeError as e:
                raise ValueError(f"paso {name!r}: parámetros incompletos o "
                                 f"inválidos ({e})") from None
        else:
            func = CHANNELS[name]
        y = func(y, **kwargs)
    return np.asarray(y, dtype=np.float32)


# --- archivos y CLI -----------------------------------------------------------

def load_audio(path: str) -> Audio:
    """Lee un archivo, lo pasa a mono y a 16 kHz."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != SR:
        g = np.gcd(int(sr), SR)
        mono = resample_poly(mono, SR // g, int(sr) // g)
    return mono.astype(np.float32)


def save_audio(path: str, x: Audio) -> None:
    sf.write(path, np.clip(x, -1.0, 1.0), SR, subtype="PCM_16")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        print("uso: python -m dflab.channels entrada.wav salida.wav SPEC\n"
              f"códecs: {', '.join(list_channels())}", file=sys.stderr)
        return 2
    try:
        save_audio(argv[1], apply_chain(load_audio(argv[0]), argv[2]))
    except (ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
