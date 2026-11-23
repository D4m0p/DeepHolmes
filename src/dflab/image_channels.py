"""Simulador de canal de imágenes: recompresión, reescalado y ruido.

Convención: entrada y salida son PIL.Image.Image en modo RGB (la entrada se
convierte a RGB al inicio).

Gramática de `apply_chain`: la misma que `dflab.channels` (pasos separados
por "+", `NOMBRE`, `NOMBRE=VALOR` como atajo del parámetro principal y
`NOMBRE:k=v,k=v`). Pasos y parámetros válidos:

    clean                       identidad (devuelve copia)
    jpeg   (principal q)        q (1-95, defecto 75), subsampling (0|1|2,
                                defecto 2 = 4:2:0)
    resize (principal max)      max: lado largo máximo en px (defecto 1600);
                                LANCZOS, nunca agranda
    scale  (principal f)        f: factor 0 < f <= 4 (defecto 1.0); BICUBIC
    crop   (principal pct)      pct: 0 <= pct < 50, porcentaje total quitado
                                del ancho y del alto (mitad por lado)
    blur   (principal sigma)    sigma: desenfoque gaussiano (defecto 1.0)
    noise  (principal sigma)    sigma: ruido gaussiano aditivo en niveles
                                0-255 (defecto 5.0), recortado a [0, 255]
    png                         ida y vuelta por PNG (sin pérdida)

Preajustes (aproximaciones; no afirman replicar la plataforma exacta, no
admiten parámetros y se expanden a sus pasos en el lugar donde aparecen):

    whatsapp        = resize max=1600 + jpeg q=75
    social          = resize max=1080 + jpeg q=80
    screenshot      = scale f=0.8 + png
    screenshot_jpeg = scale f=0.8 + jpeg q=85

Una clave repetida o desconocida es error. Los pasos se aplican en el orden
escrito; cada paso aleatorio usa la semilla `seed + índice_del_paso` (índice
tras expandir los preajustes), así que spec y semilla fijan la salida.

Ejemplos: "jpeg=40", "resize=800+jpeg:q=60,subsampling=0", "whatsapp+crop=10".

CLI: python -m dflab.image_channels entrada.png salida.png "whatsapp+crop=10"
"""
from __future__ import annotations

import io
import sys
from typing import Callable

import numpy as np
from PIL import Image, ImageFilter

from dflab.channels import _convert

Img = Image.Image

_LANCZOS = Image.Resampling.LANCZOS
_BICUBIC = Image.Resampling.BICUBIC


def _rgb(img: Img) -> Img:
    return img.convert("RGB")


# --- pasos ------------------------------------------------------------------

def clean(img: Img) -> Img:
    return img.copy()


def jpeg(img: Img, q: int = 75, subsampling: int = 2) -> Img:
    if not 1 <= q <= 95:
        raise ValueError(f"q fuera de [1, 95]: {q}")
    if subsampling not in (0, 1, 2):
        raise ValueError(f"subsampling debe ser 0, 1 o 2: {subsampling}")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(q), subsampling=int(subsampling))
    buf.seek(0)
    return _rgb(Image.open(buf)).copy()


def resize(img: Img, max: int = 1600) -> Img:  # noqa: A002 (nombre de la spec)
    if max < 1:
        raise ValueError(f"max debe ser >= 1: {max}")
    w, h = img.size
    long_side = w if w >= h else h
    if long_side <= max:
        return img.copy()
    k = max / long_side
    return img.resize((round(w * k) or 1, round(h * k) or 1), _LANCZOS)


def scale(img: Img, f: float = 1.0) -> Img:
    if not 0 < f <= 4:
        raise ValueError(f"f fuera de (0, 4]: {f}")
    w, h = img.size
    return img.resize((max(1, round(w * f)),
                       max(1, round(h * f))), _BICUBIC)


def crop(img: Img, pct: float = 0.0) -> Img:
    if not 0 <= pct < 50:
        raise ValueError(f"pct fuera de [0, 50): {pct}")
    w, h = img.size
    nw = max(1, round(w * (1 - pct / 100)))
    nh = max(1, round(h * (1 - pct / 100)))
    left, top = (w - nw) // 2, (h - nh) // 2
    return img.crop((left, top, left + nw, top + nh))


def blur(img: Img, sigma: float = 1.0) -> Img:
    if sigma < 0:
        raise ValueError(f"sigma debe ser >= 0: {sigma}")
    return img.filter(ImageFilter.GaussianBlur(sigma))


def noise(img: Img, sigma: float = 5.0, seed: int = 0) -> Img:
    if sigma < 0:
        raise ValueError(f"sigma debe ser >= 0: {sigma}")
    rng = np.random.default_rng(seed)
    a = np.asarray(img, dtype=np.float64)
    a = a + rng.normal(0.0, sigma, a.shape)
    return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8), "RGB")


def png(img: Img) -> Img:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return _rgb(Image.open(buf)).copy()


CHANNELS: dict[str, Callable[..., Img]] = {
    "clean": clean,
    "jpeg": jpeg,
    "resize": resize,
    "scale": scale,
    "crop": crop,
    "blur": blur,
    "noise": noise,
    "png": png,
}

# Aproximaciones: cada preajuste es una cadena de pasos ya validada.
PRESETS: dict[str, str] = {
    "whatsapp": "resize=1600+jpeg=75",
    "social": "resize=1080+jpeg=80",
    "screenshot": "scale=0.8+png",
    "screenshot_jpeg": "scale=0.8+jpeg=85",
}

_RANDOM = {"noise"}


def list_channels() -> list[str]:
    return sorted(CHANNELS) + sorted(PRESETS)


# --- composición ------------------------------------------------------------

# nombre -> (parámetro principal, {clave de spec: (arg, conversor)})
_PARAMS: dict[str, tuple[str | None, dict]] = {
    "jpeg": ("q", {"q": ("q", int), "subsampling": ("subsampling", int)}),
    "resize": ("max", {"max": ("max", int)}),
    "scale": ("f", {"f": ("f", float)}),
    "crop": ("pct", {"pct": ("pct", float)}),
    "blur": ("sigma", {"sigma": ("sigma", float)}),
    "noise": ("sigma", {"sigma": ("sigma", float)}),
}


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
    if name in PRESETS:
        if pairs != []:
            raise ValueError(f"preajuste {name!r} no admite parámetros")
        return name, {}
    if name not in CHANNELS:
        raise ValueError(f"paso desconocido {name!r}; válidos: "
                         f"{list_channels()}")
    primary, schema = _PARAMS.get(name, (None, {}))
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


def _expand(spec: str) -> list[tuple[str, dict]]:
    steps: list[tuple[str, dict]] = []
    for s in spec.split("+"):
        name, kwargs = _parse_step(s)
        if name in PRESETS:
            steps.extend(_parse_step(p) for p in PRESETS[name].split("+"))
        else:
            steps.append((name, kwargs))
    return steps


def apply_chain(img: Img, spec: str, seed: int = 0) -> Img:
    steps = _expand(spec)  # valida todo primero
    y = _rgb(img)
    for i, (name, kwargs) in enumerate(steps):
        if name in _RANDOM:
            kwargs["seed"] = seed + i
        y = CHANNELS[name](y, **kwargs)
    return y


# --- archivos y CLI -----------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        print("uso: python -m dflab.image_channels entrada.png salida.png SPEC\n"
              f"pasos: {', '.join(list_channels())}", file=sys.stderr)
        return 2
    try:
        with Image.open(argv[0]) as im:
            out = apply_chain(im, argv[2])
        out.save(argv[1])
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
