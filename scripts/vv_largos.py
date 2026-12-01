"""Audios largos: ¿analizar varias ventanas mejora o empeora frente a los primeros 4 s?

Rehace el conjunto de verificación SIN recortar a 4 s (misma selección, misma
normalización de nivel) más los clones de OpenVoice, puntúa tropa-voice-mini en
ventanas de 64600 muestras con paso de 2 s y compara agregaciones con el Platt y
el corte 0,5 de la app (sin reajuste).
    python scripts/vv_largos.py construir | puntuar | informe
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

R = VC.R
L = R / "data" / "voz_largos"
WIN, PASO = 64600, 32000
CANALES = ["clean", "opus_voice:bitrate=12000", "amr_nb+loss=5"]


def procesar_sin_recorte(x, sr, nombre):
    od, orms = len(x) / sr, VC.rms_db(x)
    y = VC.recortar_silencio(VC.a_16k(x, sr))
    if len(y) < WIN:
        return None
    y = np.clip(y * (10 ** ((VC.TARGET_DB - VC.rms_db(y)) / 20)), -1, 1)
    VC.OUT.mkdir(parents=True, exist_ok=True)
    sf.write(VC.OUT / nombre, y, VC.SR, subtype="PCM_16")
    return VC.rasgos(y[:WIN], od, orms, sr)


def construir():
    VC.V, VC.OUT, VC.procesar = L, L / "audio", procesar_sin_recorte
    VC.main()                                   # misma selección (semilla 0) que el conjunto de 4 s
    m = pd.read_csv(L / "manifest.csv")
    filas = []
    for f in sorted((R / "data/voz_clonacion/out").glob("*.wav")):
        x, sr = sf.read(f, dtype="float32")
        n = "fake_" + f.name
        r = procesar_sin_recorte(x, sr, n)
        if r:
            filas.append(dict(filename=n, label=1, gen="vc_voz_real" if f.name.startswith("vc_") else "clon_kokoro", **r))
    pd.concat([m, pd.DataFrame(filas)], ignore_index=True).to_csv(L / "manifest.csv", index=False)


def ventanas(x):
    if len(x) <= WIN:
        return [x[:WIN]]
    ini = list(range(0, len(x) - WIN + 1, PASO))
    return [x[i:i + WIN] for i in ini]


def puntuar():
    from dflab.channels import apply_chain, load_audio
    from dflab.detectors_ssl import TorchDetector
    det = TorchDetector("tropa-voice-mini", 4)
    m = pd.read_csv(L / "manifest.csv")
    out = R / "results" / "vv_largos_scores.csv"
    hechos = set(pd.read_csv(out).channel) if out.exists() else set()
    for ch in CANALES:
        if ch in hechos:
            continue
        filas = []
        for r in m.itertuples():
            x = apply_chain(load_audio(str(L / "audio" / r.filename)), ch, seed=zlib.crc32(r.filename.encode()) % 2**31)
            fs, _ = det.score(ventanas(x))
            filas += [dict(channel=ch, filename=r.filename, label=r.label, gen=r.gen, ventana=i,
                           dur_s=len(x) / 16000, fake_score=float(s)) for i, s in enumerate(fs)]
        pd.DataFrame(filas).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(ch, len(filas), "ventanas", flush=True)


def informe():
    from dflab.app.calibrate import platt
    ab = tuple(json.loads((R / "config/umbrales.json").read_text())["voz"]["platt"]["tropa-voice-mini"])
    d = pd.read_csv(R / "results" / "vv_largos_scores.csv")
    d["p"] = platt(d.fake_score.to_numpy(), ab)
    def top30(s):
        s = np.sort(s.to_numpy())[::-1]
        return s[:max(1, int(np.ceil(0.3 * len(s))))].mean()
    ag = d.groupby(["channel", "filename", "label", "gen"]).agg(
        n=("p", "size"), primera=("p", "first"), media=("p", "mean"), mediana=("p", "median"),
        maximo=("p", "max"), minimo=("p", "min"), top30=("p", top30)).reset_index()
    md = ["# Audios largos: primera ventana frente a varias ventanas (tropa-voice-mini, sin reajuste)", "",
          f"{ag.filename.nunique()} audios ({(ag[ag.channel == 'clean'].label == 0).sum()} reales); "
          f"ventanas de 4,04 s con paso de 2 s; media de {ag[ag.channel == 'clean'].n.mean():.1f} ventanas por audio. "
          "Acierto = proporción bien clasificada con p >= 0,5 «generado», p < 0,5 «real».", "",
          "| Canal | Regla | Reales bien («real») | Falsos bien («generado») | Peor grupo de falsos |", "|---|---|---|---|---|"]
    for ch in CANALES:
        a = ag[ag.channel == ch]
        for regla in ("primera", "media", "mediana", "top30", "maximo", "minimo"):
            re_ok = np.mean(a[a.label == 0][regla] < 0.5)
            fk = a[a.label == 1]
            por = fk.groupby("gen")[regla].apply(lambda s: np.mean(s >= 0.5))
            md.append(f"| {ch} | {regla} | {re_ok:.3f} | {np.mean(fk[regla] >= 0.5):.3f} | {por.idxmin()} {por.min():.3f} |")
    (R / "results" / "vv_largos_informe.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    {"construir": construir, "puntuar": puntuar, "informe": informe}[sys.argv[1]]()
