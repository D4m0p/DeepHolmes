"""Pruebas del simulador de canal de imágenes (imágenes sintéticas)."""
import numpy as np
import pytest
from PIL import Image

from dflab import image_channels as ic


def _img(w=200, h=120, mode="RGB", seed=0):
    rng = np.random.default_rng(seed)
    gy, gx = np.mgrid[0:h, 0:w]
    base = np.stack([gx * 255 // w, gy * 255 // h, (gx + gy) % 256], axis=-1)
    a = np.clip(base + rng.normal(0, 20, base.shape), 0, 255).astype(np.uint8)
    im = Image.fromarray(a, "RGB")
    return im if mode == "RGB" else im.convert(mode)


def _arr(im):
    return np.asarray(im, dtype=np.float64)


def _err(a, b):
    return float(np.mean((_arr(a) - _arr(b)) ** 2))


def test_clean_identidad_y_copia():
    x = _img()
    y = ic.apply_chain(x, "clean")
    assert y is not x and y.mode == "RGB"
    assert np.array_equal(_arr(x), _arr(y))


def test_jpeg_cambia_pixeles_y_q_baja_da_mas_error():
    x = _img()
    lo, hi = ic.apply_chain(x, "jpeg=20"), ic.apply_chain(x, "jpeg=90")
    assert _err(x, hi) > 0
    assert _err(x, lo) > _err(x, hi)
    assert lo.size == x.size and lo.mode == "RGB"


def test_jpeg_subsampling():
    x = _img()
    y = ic.apply_chain(x, "jpeg:q=80,subsampling=0")
    assert y.size == x.size
    assert _err(x, y) != _err(x, ic.apply_chain(x, "jpeg:q=80,subsampling=2"))


def test_resize_lado_largo_y_no_agranda():
    x = _img(400, 200)
    y = ic.apply_chain(x, "resize=100")
    assert max(y.size) == 100 and y.size == (100, 50)
    z = ic.apply_chain(x, "resize=1000")
    assert z.size == x.size
    assert ic.apply_chain(_img(100, 300), "resize=150").size == (50, 150)


def test_scale_y_crop_tamanos():
    x = _img(200, 100)
    assert ic.apply_chain(x, "scale=0.5").size == (100, 50)
    assert ic.apply_chain(x, "scale=2").size == (400, 200)
    assert ic.apply_chain(_img(3, 3), "scale=0.1").size == (1, 1)
    assert ic.apply_chain(x, "crop=10").size == (180, 90)
    assert ic.apply_chain(x, "crop=0").size == x.size


def test_crop_centrado():
    x = _img(200, 100)
    y = ic.apply_chain(x, "crop=10")
    assert np.array_equal(_arr(y), _arr(x)[5:95, 10:190])


def test_blur_suaviza():
    x = _img()
    y = ic.apply_chain(x, "blur=2")
    assert y.size == x.size and _err(x, y) > 0
    assert _arr(y).std() < _arr(x).std()


def test_noise_determinista_y_semilla():
    x = _img()
    a = ic.apply_chain(x, "noise=10", seed=3)
    b = ic.apply_chain(x, "noise=10", seed=3)
    c = ic.apply_chain(x, "noise=10", seed=4)
    assert np.array_equal(_arr(a), _arr(b))
    assert not np.array_equal(_arr(a), _arr(c))
    assert _err(x, a) > 0


def test_noise_recortado():
    x = Image.new("RGB", (32, 32), (255, 0, 128))
    a = _arr(ic.apply_chain(x, "noise:sigma=50"))
    assert a.min() >= 0 and a.max() <= 255


def test_png_sin_perdida():
    x = _img()
    y = ic.apply_chain(x, "png")
    assert np.array_equal(_arr(x), _arr(y))


@pytest.mark.parametrize("spec,size", [
    ("whatsapp", (160, 96)),
    ("social", (108, 65)),
    ("screenshot", (160, 96)),
    ("screenshot_jpeg", (160, 96)),
])
def test_preajustes_tamano(spec, size):
    x = _img(200, 120)
    if spec == "whatsapp":
        x = _img(3200, 1920)
        size = (1600, 960)
    if spec == "social":
        x = _img(2160, 1300)
        size = (1080, 650)
    y = ic.apply_chain(x, spec)
    assert y.size == size and y.mode == "RGB"


def test_preajuste_con_paso_extra():
    x = _img(3200, 1920)
    assert ic.apply_chain(x, "whatsapp+crop=10").size == (1440, 864)


def test_preajuste_equivale_a_sus_pasos():
    x = _img(2000, 1000)
    a = ic.apply_chain(x, "whatsapp")
    b = ic.apply_chain(x, "resize=1600+jpeg=75")
    assert np.array_equal(_arr(a), _arr(b))


def test_errores():
    x = _img()
    with pytest.raises(ValueError, match="desconocido"):
        ic.apply_chain(x, "jpeg:calidad=5")
    with pytest.raises(ValueError, match="repetido"):
        ic.apply_chain(x, "jpeg:q=5,q=6")
    with pytest.raises(ValueError, match="desconocido"):
        ic.apply_chain(x, "wavelet")
    with pytest.raises(ValueError):
        ic.apply_chain(x, "clean=3")
    with pytest.raises(ValueError):
        ic.apply_chain(x, "whatsapp=3")
    with pytest.raises(ValueError):
        ic.apply_chain(x, "crop=50")
    with pytest.raises(ValueError):
        ic.apply_chain(x, "scale=0")
    with pytest.raises(ValueError):
        ic.apply_chain(x, "jpeg=abc")
    with pytest.raises(ValueError):
        ic.apply_chain(x, "jpeg+")


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
def test_entrada_se_convierte_a_rgb(mode):
    x = _img(mode=mode)
    assert ic.apply_chain(x, "clean").mode == "RGB"
    assert ic.apply_chain(x, "jpeg=70").mode == "RGB"


def test_list_channels():
    names = ic.list_channels()
    assert "jpeg" in names and "whatsapp" in names


def test_cli(tmp_path):
    src, dst = tmp_path / "a.png", tmp_path / "b.png"
    _img(200, 100).save(src)
    assert ic.main([str(src), str(dst), "crop=10"]) == 0
    assert Image.open(dst).size == (180, 90)
    assert ic.main([str(src), str(dst), "nada"]) == 1
    assert ic.main([]) == 2
