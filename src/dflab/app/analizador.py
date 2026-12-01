"""Analizador: inspección, detectores, regla de abstención y textos en un `Resultado`.

Los puntajes que entran a Platt son los mismos que se guardaron al calibrar
(results/*_scores.csv): en voz, `fake_score` de `TorchDetector.score` (un solo detector, tropa-voice-mini); en imagen,
el logit crudo de `.logits` (sin sumar `bias`, que solo se usa para `p_fake`).
"""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from dflab.app.calibrate import _desacuerdo, decide, platt
from dflab.app.inspeccion import cargar_audio, cargar_imagen, inspeccionar
from dflab.app.textos import TITULO, Razon, consejo, razones

FS = 16000
MIN_SEGUNDOS = 2.0
MIN_RMS = 1e-4
VENTANA = 64600     # igual a dflab.detectors.WINDOW
PASO = 32000        # 2 s entre ventanas
MAX_SEGUNDOS = 30   # solo se analizan los primeros 30 s; p = media de las ventanas
NOMBRES = {"voz": ("tropa-voice-mini",), "imagen": ("commfor384", "commfor_frontier")}


@dataclass
class Resultado:
    veredicto: str
    titulo: str
    pista: str
    experimental: bool
    razones: list[Razon]
    consejo: str
    segundos: float

    def a_dict(self) -> dict:
        return {**asdict(self), "razones": [{"tipo": r.tipo, "texto": r.texto}
                                            for r in self.razones]}


def _cargar_pista(pista: str) -> dict:
    if os.environ.get("DFLAB_HILOS"):
        hilos = int(os.environ["DFLAB_HILOS"])
    elif hasattr(os, "sched_getaffinity"):
        hilos = len(os.sched_getaffinity(0)) or 1
    else:
        hilos = os.cpu_count() or 1
    if pista == "voz":
        from dflab.detectors_ssl import TorchDetector
        return {n: TorchDetector(n, threads=min(hilos, 4)) for n in NOMBRES["voz"]}
    from dflab.image_detectors import CommFor384, CommForFrontier
    return {"commfor384": CommFor384(threads=hilos),
            "commfor_frontier": CommForFrontier(threads=hilos)}


def _cargar_detectores(umbrales: dict) -> dict:
    """Solo las pistas con algún umbral activo: las otras nunca llegan a los detectores."""
    out: dict = {}
    for pista in NOMBRES:
        if umbrales[pista]["low"] is not None or umbrales[pista]["high"] is not None:
            out.update(_cargar_pista(pista))
    return out


def ventanas(x: np.ndarray) -> list[np.ndarray]:
    """Ventanas de VENTANA muestras con paso de 2 s dentro de los primeros MAX_SEGUNDOS.

    Un audio más corto que una ventana va entero (el detector lo repite hasta llenarla).
    Medido en results/vv_largos_informe.md: la media mejora los reales con canal malo
    frente a la primera ventana sola; diluye audios con solo un fragmento falso.
    """
    x = x[:MAX_SEGUNDOS * FS]
    if len(x) <= VENTANA:
        return [x]
    return [x[i:i + VENTANA] for i in range(0, len(x) - VENTANA + 1, PASO)]


class Analizador:
    def __init__(self, umbrales: dict, detectores: dict | None = None):
        self.umbrales = umbrales
        self.detectores = detectores if detectores is not None else _cargar_detectores(umbrales)

    def analizar(self, ruta: Path) -> Resultado:
        t0 = time.time()
        h = inspeccionar(ruta)
        cfg = self.umbrales[h.pista]
        motivo = None
        entrada = None
        if h.pista == "voz":
            entrada = cargar_audio(ruta)
            if len(entrada) / FS < MIN_SEGUNDOS:
                motivo = "corto"
            elif np.sqrt(np.mean(entrada[:VENTANA].astype(np.float64) ** 2)) < MIN_RMS:
                motivo = "silencio"
        if motivo is None and cfg["low"] is None and cfg["high"] is None:
            motivo = "sin_veredicto"
        veredicto = "duda"
        if motivo is None:
            if entrada is None:
                entrada = cargar_imagen(ruta)
            p1, p2 = self._probabilidades(h.pista, cfg, entrada)
            if _desacuerdo(p1, p2):
                motivo = "desacuerdo"
            else:
                veredicto = decide(p1, p2, cfg["low"], cfg["high"])
        return Resultado(
            veredicto=veredicto,
            titulo=TITULO[veredicto],
            pista=h.pista,
            experimental=h.pista == "voz",
            razones=razones(h, veredicto, motivo),
            consejo=consejo(h.pista, veredicto),
            segundos=round(time.time() - t0, 2),
        )

    def _probabilidades(self, pista: str, cfg: dict, entrada) -> tuple[float, float]:
        ps = []
        for nombre in NOMBRES[pista]:
            det = self.detectores[nombre]
            if pista == "voz":
                puntaje = det.score(ventanas(entrada))[0]
            else:
                puntaje = det.logits([entrada])
            ps.append(float(np.mean(platt(puntaje, tuple(cfg["platt"][nombre])))))
        return ps[0], ps[-1]     # voz usa un solo detector: p1 = p2
