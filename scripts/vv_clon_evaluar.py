"""Evalúa tropa-voice-mini sobre voces clonadas (OpenVoice v2) con la calibración de la app.

Normaliza igual que vv_construir (16 kHz, recorte, 64600 muestras, RMS fijo), aplica
los 10 canales y puntúa. Platt y corte 0,5 de config/umbrales.json, sin reajuste.
Salida: results/vv_clon_scores.csv e results/vv_clon_informe.md
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vv_construir as VC  # noqa: E402
from dflab import metrics  # noqa: E402
from dflab.app.calibrate import platt  # noqa: E402
from dflab.channels import apply_chain, load_audio  # noqa: E402
from dflab.eval_audio import DEFAULT_CHANNELS  # noqa: E402

R = VC.R
C = R / "data" / "voz_clonacion"
VC.OUT = C / "audio"


def preparar() -> pd.DataFrame:
    filas = []
    for f in sorted(list((C / "out").glob("clon_*.wav")) + list((C / "out").glob("vc_*.wav"))):
        x, sr = sf.read(f, dtype="float32")
        n = "fake_" + f.name
        r = VC.procesar(x, sr, n)
        if r:
            filas.append(dict(filename=n, label=1, gen="vc_voz_real" if f.name.startswith("vc_") else "clon_base_kokoro", **r))
    m = pd.DataFrame(filas)
    m.to_csv(C / "manifest_clon.csv", index=False)
    return m


def puntuar(m: pd.DataFrame) -> pd.DataFrame:
    out = R / "results" / "vv_clon_scores.csv"
    if out.exists():
        return pd.read_csv(out)
    from dflab.detectors_ssl import TorchDetector
    det = TorchDetector("tropa-voice-mini", 4)
    audio = [load_audio(str(C / "audio" / f)) for f in m.filename]
    partes = []
    for ch in DEFAULT_CHANNELS:
        ys = [apply_chain(x, ch, seed=zlib.crc32(f.encode()) % 2**31) for x, f in zip(audio, m.filename)]
        fs, _ = det.score(ys)
        d = m[["filename", "label", "gen"]].copy()
        d.insert(0, "channel", ch)
        d["fake_score"] = fs
        partes.append(d)
        print(ch, flush=True)
    df = pd.concat(partes)
    df.to_csv(out, index=False)
    return df


def informe(cl: pd.DataFrame) -> str:
    ab = tuple(json.loads((R / "config/umbrales.json").read_text())["voz"]["platt"]["tropa-voice-mini"])
    re = pd.read_csv(R / "results/vv_tropa-voice-mini_scores.csv")
    re = re[re.label == 0]
    cl = cl.assign(p=platt(cl.fake_score.to_numpy(), ab))
    re = re.assign(p=platt(re.fake_score.to_numpy(), ab))
    md = ["# Voces clonadas (OpenVoice v2) frente a tropa-voice-mini, sin reajuste", "",
          f"{cl.filename.nunique()} clones con OpenVoice v2 (sin marca de agua): 60 con voz base de Kokoro y 60 de voz "
          f"humana real convertida al timbre de otra persona (20 hablantes de MLS como objetivo), frente a "
          f"{re.filename.nunique()} reales del conjunto de verificación. Los dos grupos se marcan igual; se informan juntos. "
          "Platt y corte 0,5 de la app.", "",
          "| Canal | Clones marcados «generado» | Reales marcados «generado» | AUROC clones vs reales |", "|---|---|---|---|"]
    for ch in DEFAULT_CHANNELS:
        a, b = cl[cl.channel == ch], re[re.channel == ch]
        au = metrics.auroc(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a.fake_score, b.fake_score])
        md.append(f"| {ch} | {np.mean(a.p >= 0.5):.2f} | {np.mean(b.p >= 0.5):.2f} | {au:.3f} |")
    a = cl[cl.channel == "clean"]
    md += ["", f"Clean: puntaje medio de los clones {a.fake_score.mean():.2f} (mín {a.fake_score.min():.2f}); "
           f"clones por debajo del corte 0,5 (pasan por reales): {int((a.p < 0.5).sum())} de {len(a)}."]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    m = preparar()
    md = informe(puntuar(m))
    (R / "results" / "vv_clon_informe.md").write_text(md)
    print(md)
