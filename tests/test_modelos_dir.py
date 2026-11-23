"""DFLAB_MODELOS_DIR redirige la ubicación de los pesos sin cambiar el valor por defecto."""
import importlib

import pytest

import dflab.detectors as detectors
import dflab.image_detectors as image_detectors


@pytest.fixture
def recargar():
    yield
    importlib.reload(detectors)
    importlib.reload(image_detectors)


def test_por_defecto_es_models_del_repo(monkeypatch, recargar):
    monkeypatch.delenv("DFLAB_MODELOS_DIR", raising=False)
    importlib.reload(detectors)
    importlib.reload(image_detectors)
    assert detectors.ROOT == image_detectors.ROOT / "models"
    assert image_detectors.MODELOS == image_detectors.ROOT / "models"


def test_variable_redirige_los_pesos(monkeypatch, tmp_path, recargar):
    monkeypatch.setenv("DFLAB_MODELOS_DIR", str(tmp_path))
    importlib.reload(detectors)
    importlib.reload(image_detectors)
    assert detectors.MODELS["aasist"] == tmp_path / "aasist" / "aasist.onnx"
    assert image_detectors.MODELOS == tmp_path
