"""Control independiente: voz sintética de Piper (VITS, español) generada localmente.

Genera data/control_piper/*.wav con 4 voces x 12 frases y las puntúa con los
detectores SSL (primeras 64600 muestras) contra las reales de la muestra de
VoxENES. Sirve para ver si un detector marca como falso un generador que
ninguna de las dos muestras contiene (no prueba ausencia de contaminación).
    python scripts/control_piper.py tropa-voice-mini [mms300m-antideepfake]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dflab import eval_audio as E
from dflab.channels import load_audio
from dflab.detectors_ssl import TorchDetector
from dflab.metrics import auroc

R = Path(__file__).resolve().parents[1]
OUT = R / "data" / "control_piper"
PIPER = "/home/damo/vault/.jarvis-app/.venv/bin/piper"
VOCES = Path("/home/damo/vault/.jarvis-app/var/modelos/piper")
VOZ = ["es_MX-ald-medium", "es_ES-davefx-medium", "es_ES-sharvard-medium", "es_MX-claude-high"]
FRASES = [
    "Buenos días, le llamo del banco para confirmar una transferencia pendiente a su nombre.",
    "La reunión de mañana se trasladó a las tres de la tarde, en la sala grande del segundo piso.",
    "Por favor, no comparta este código con nadie, ni siquiera con el personal de soporte técnico.",
    "El clima en la costa será soleado durante el fin de semana, con vientos suaves del oeste.",
    "Necesito que me envíe el informe antes del viernes, así podemos revisarlo con calma el lunes.",
    "Mi abuela solía contarme historias de su pueblo mientras preparábamos el pan por la mañana.",
    "El tren con destino a la capital saldrá por la vía número cuatro en diez minutos.",
    "Gracias por comunicarse con nosotros; su llamada es muy importante y será atendida en breve.",
    "Los resultados del estudio muestran una mejora clara respecto al año anterior en todas las regiones.",
    "Si usted no reconoce esta compra, responda a este mensaje y bloquearemos su tarjeta de inmediato.",
    "Ayer fuimos al mercado y compramos tomates, cebollas y un poco de cilantro fresco para la cena.",
    "La conferencia comenzará puntualmente; le pedimos que apague sus teléfonos móviles antes de entrar.",
]


def generar() -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    ficheros = []
    for v in VOZ:
        for i, t in enumerate(FRASES):
            f = OUT / f"{v}_{i:02d}.wav"
            if not f.exists():
                subprocess.run([PIPER, "--model", str(VOCES / f"{v}.onnx"), "--output_file", str(f)],
                               input=t.encode(), check=True, capture_output=True)
            ficheros.append(f)
    return ficheros


def main() -> None:
    fs = generar()
    s = E.build_sample_voxenes(150, 300)
    real = s[(s.label == 0) & (s.split == "test")].filename.tolist()
    reales = [load_audio(str(E.VOX / f)) for f in real]
    piper = [load_audio(str(f)) for f in fs]
    for m in sys.argv[1:]:
        d = TorchDetector(m, 4)
        sr, _ = d.score(reales)
        sp, _ = d.score(piper)
        y = np.r_[np.zeros(len(sr)), np.ones(len(sp))]
        s_all = np.r_[sr, sp]
        thr = (np.median(sr) + 0.0)  # referencia: mediana de las reales (informativo)
        df = pd.DataFrame({"voz": [f.name.rsplit("_", 1)[0] for f in fs], "score": sp})
        print(f"\n== {m}: reales n={len(sr)} (media {sr.mean():.2f}, max {sr.max():.2f}); "
              f"Piper n={len(sp)} (media {sp.mean():.2f}, min {sp.min():.2f})")
        print(f"AUROC Piper vs reales VoxENES (test): {auroc(y, s_all):.3f}; "
              f"Piper con score > max(real): {(sp > sr.max()).sum()}/{len(sp)}; "
              f"score>0: {(sp > 0).sum()}/{len(sp)}")
        df.to_csv(R / "results" / f"control_piper_{m}_scores.csv", index=False)
        from dflab.app import calibrate as C
        v = pd.read_csv(R / "results" / f"{m}_voxenes_scores.csv")
        v = v[(v.channel == "clean") & (v.split == "cal")]
        ab = C.fit_platt(v.fake_score.to_numpy(), v.label.to_numpy())
        pp, pr = C.platt(sp, ab), C.platt(sr, ab)
        print(f"Platt (VoxENES cal, clean): Piper marcado generado (p>=0,5): {(pp >= 0.5).sum()}/{len(pp)}; "
              f"reales marcadas generado: {(pr >= 0.5).sum()}/{len(pr)}")
        df["p"] = pp
        print(df.assign(gen=df.p >= 0.5).groupby("voz").gen.sum().to_string())
        print(df.groupby("voz").score.agg(["count", "mean", "min", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
