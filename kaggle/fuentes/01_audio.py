# %% [markdown]
# # DeepHolmes · Parte 1: audio (clonación moderna en español)
#
# 1. **Voces reales:** Multilingual LibriSpeech en español (corpus de OpenSLR 94, CC-BY-4.0; se baja del espejo oficial de Facebook en Hugging Face, solo `test`, `dev` y `9_hours`, unos 460 MB en vez de los 14 GB del tar completo).
# 2. **Clones:** cada hablante aporta una referencia de 10–17 s; F5-TTS (`jpgallegoar/F5-Spanish`) y XTTS-v2 (`coqui/XTTS-v2`) dicen `CLIPS_POR_HABLANTE` frases de *otros* hablantes con esa voz. F5 corre en la GPU 0 y XTTS en la GPU 1, a la vez.
# 3. **Evaluación:** el detector de voz de DeepHolmes (`tropa-voice-mini`) con la regla de la app (media de Platt por ventanas de 4 s en los primeros 30 s, «generado» si p ≥ 0,5), **sin reajuste**, en 4 canales: limpio, Opus 12 kbps, AMR-NB con 5 % de pérdida y nota de voz de WhatsApp simulada (Ogg/Opus 18,5 kbps, por el analizador completo de la app).
#
# **Antes de ejecutar:** *Settings → Accelerator → GPU T4 x2* e *Internet → On*. El secreto `HF_TOKEN` es opcional aquí (acelera descargas).
# Ejecutar con **Save Version → Save & Run All**: tarda ~1 h 15 min y la salida queda en *Output* (`resultados_audio/`).
#
# Licencias: MLS CC-BY-4.0; XTTS-v2 CPML (solo uso no comercial); F5-TTS base CC-BY-NC. Todo es evaluación. Mantenga el notebook **privado**.

# %%
# Parámetros
N_HABLANTES = 50          # 20 de test + 20 de dev + el resto de 9_hours (hablantes de train)
CLIPS_POR_HABLANTE = 5    # frases clonadas por hablante y por modelo; también reales por hablante
GUARDAR_CLIPS = True      # zip FLAC con referencias, reales y clones en la salida (privada)

# @COMUN verificar

# @REQ evaluacion
# @REQ f5
# @REQ xtts

# %%
# Entornos: evaluación (Python 3.14), F5-TTS y XTTS-v2 (Python 3.10). ~8-12 min la primera vez.
# @COMUN entornos
PY = crear_entornos({"evaluacion": "3.14", "f5": "3.10", "xtts": "3.10"})
pesos_deepholmes(PY["evaluacion"])
ffmpeg_completo(PY["evaluacion"])
# El detector de voz se importa ya: si falta una dependencia, falla ahora y no tras generar los clones.
sh([PY["evaluacion"], "-c", "import dflab.detectors_ssl, dflab.app.analizador"])
SALIDA = Path("/kaggle/working/resultados_audio")
SALIDA.mkdir(parents=True, exist_ok=True)
os.environ.update(DH_TRABAJO=str(TRABAJO), DH_SALIDA=str(SALIDA), DH_REPO=str(REPO),
                  DH_N_HABLANTES=str(N_HABLANTES), DH_CLIPS=str(CLIPS_POR_HABLANTE))

# @COMUN gpu

# %%writefile /tmp/dh/scripts/datos_mls.py
"""Elige hablantes de MLS español, sus referencias, sus audios reales de comparación y los textos.

Hablantes: todos los de test (20) y dev (20) y, si hacen falta más, de 9_hours (subconjunto de train),
con semilla fija. Por hablante: una referencia de 10-17 s (con su transcripción), CLIPS audios reales
de 9-16 s (otros enunciados del mismo hablante) y CLIPS textos de 9-16 s dichos por OTROS hablantes.
Los reales se normalizan como en la verificación local (vv_largos.procesar_sin_recorte: 16 kHz,
recorte de silencio, RMS fijo). Escribe encargos.csv y reales.csv.
"""
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

import vv_construir as VC
import vv_largos as VL

T = Path(os.environ["DH_TRABAJO"]) / "audio"
N, K = int(os.environ["DH_N_HABLANTES"]), int(os.environ["DH_CLIPS"])
REV = "2e83e61823b4c47dcbcb1980bb88601274127609"   # facebook/multilingual_librispeech, 2026-12-10
REFS, EVAL = T / "refs", T / "eval"
REFS.mkdir(parents=True, exist_ok=True)
VC.OUT = EVAL
rng = np.random.default_rng(0)

partes = []
for split, archivo in [("test", "test"), ("dev", "dev"), ("9h", "9_hours")]:
    p = hf_hub_download("facebook/multilingual_librispeech", f"spanish/{archivo}-00000-of-00001.parquet",
                        repo_type="dataset", revision=REV)
    d = pq.read_table(p).to_pandas()
    d["split"], d["speaker_id"] = split, d.speaker_id.astype(str)
    partes.append(d)
    print(split, len(d), "enunciados,", d.speaker_id.nunique(), "hablantes", flush=True)
d = pd.concat(partes, ignore_index=True)

orden = []
for split in ("test", "dev", "9h"):
    hs = sorted(d[d.split == split].speaker_id.unique())
    orden += [(h, split) for h in (rng.permutation(hs) if split == "9h" else hs)]

elegidos, usados = [], set()
for h, split in orden:
    if len(elegidos) == N:
        break
    if h in {e[0] for e in elegidos}:
        continue
    x = d[(d.speaker_id == h) & (d.split == split)]
    refs = x[x.audio_duration.between(10, 17)].sort_values("id")
    if refs.empty:
        continue
    ref = refs.iloc[int(rng.integers(len(refs)))]
    otros = x[x.audio_duration.between(9, 16) & (x.id != ref.id)].sort_values("id")
    if len(otros) < K:
        continue
    reales = otros.iloc[rng.permutation(len(otros))[:K]]
    elegidos.append((h, ref, reales))
    usados |= {ref.id, *reales.id}
assert len(elegidos) == N, f"solo {len(elegidos)} hablantes con material suficiente"

pool = d[d.audio_duration.between(9, 16) & ~d.id.isin(usados)].sample(frac=1, random_state=0)
encargos, filas_reales, tomados = [], [], set()
for h, ref, reales in elegidos:
    y, sr = sf.read(io.BytesIO(ref.audio["bytes"]))
    ref_file = REFS / f"ref_{h}.wav"
    sf.write(ref_file, y, sr)
    for j, r in enumerate(reales.itertuples()):
        x, sr = sf.read(io.BytesIO(r.audio["bytes"]), dtype="float32")
        nombre = f"real_mls_{h}_{j}.wav"
        if VL.procesar_sin_recorte(x, sr, nombre):
            filas_reales.append(dict(filename=nombre, label=0, gen="real_mls", speaker=h, split=ref.split, id=r.id))
    k = 0
    for r in pool[pool.speaker_id != h].itertuples():
        if r.id in tomados:
            continue
        tomados.add(r.id)
        encargos.append(dict(speaker=h, split=ref.split, k=k, ref_file=str(ref_file),
                             ref_texto=ref.transcript.strip(), texto_id=r.id, texto=r.transcript.strip()))
        k += 1
        if k == K:
            break
pd.DataFrame(encargos).to_csv(T / "encargos.csv", index=False)
pd.DataFrame(filas_reales).to_csv(T / "reales.csv", index=False)
print(f"{N} hablantes ({pd.Series([e[1].split for e in elegidos]).value_counts().to_dict()}), "
      f"{len(encargos)} encargos, {len(filas_reales)} reales", flush=True)

# %%
t0 = time.time()
sh([PY["evaluacion"], f"{TRABAJO}/scripts/datos_mls.py"])
print(f"datos: {time.time() - t0:.0f} s")

# %%writefile /tmp/dh/scripts/gen_f5.py
"""F5-TTS con el ajuste en español jpgallegoar/F5-Spanish, en la GPU indicada.

Igual que scripts/vv_moderna_f5.py de la versión local (CPU), cambiando solo el dispositivo:
arquitectura F5TTS_Base, vocabulario propio del ajuste, infer_process directo (F5TTS.infer recorta
la referencia a 12 s y la transcripción dejaría de corresponder), semilla = número de frase.
    python gen_f5.py cuda:0
"""
import csv
import os
import sys
import time
from pathlib import Path

import soundfile as sf
from f5_tts.api import F5TTS
from f5_tts.infer.utils_infer import infer_process
from f5_tts.model.utils import seed_everything
from huggingface_hub import hf_hub_download

DEV = sys.argv[1]
T = Path(os.environ["DH_TRABAJO"]) / "audio"
OUT = T / "clones" / "f5"
OUT.mkdir(parents=True, exist_ok=True)
MAN = T / "clones" / "manifest_f5.csv"
REPO, REV = "jpgallegoar/F5-Spanish", "4765c14ffd01075479c2fde8615831acc0adca9a"
encargos = sorted(csv.DictReader(open(T / "encargos.csv")), key=lambda e: (int(e["k"]), e["speaker"]))
modelo = F5TTS(model="F5TTS_Base", device=DEV,
               ckpt_file=hf_hub_download(REPO, "model_1250000.safetensors", revision=REV),
               vocab_file=hf_hub_download(REPO, "vocab.txt", revision=REV))
with open(MAN, "w", newline="") as f:
    w = csv.DictWriter(f, ["archivo", "modelo", "speaker", "k", "duracion_s", "sr", "segundos_gpu"])
    w.writeheader()
    for i, e in enumerate(encargos):
        t0 = time.time()
        seed_everything(int(e["k"]))
        y, sr, _ = infer_process(e["ref_file"], e["ref_texto"] + ". ", e["texto"], modelo.ema_model,
                                 modelo.vocoder, modelo.mel_spec_type, show_info=lambda *a: None, device=DEV)
        nombre = OUT / f"f5_{e['speaker']}_{e['k']}.wav"
        sf.write(nombre, y, sr)
        w.writerow(dict(archivo=str(nombre), modelo="f5-tts-spanish", speaker=e["speaker"], k=e["k"],
                        duracion_s=round(len(y) / sr, 2), sr=sr, segundos_gpu=round(time.time() - t0, 2)))
        f.flush()
        print(f"f5 {i + 1}/{len(encargos)}: {len(y) / sr:.1f} s de audio en {time.time() - t0:.1f} s", flush=True)

# %%writefile /tmp/dh/scripts/gen_xtts.py
"""XTTS-v2 (coqui/XTTS-v2, revisión fija del repo oficial) en la GPU indicada.

Igual que scripts/vv_moderna_xtts.py de la versión local (CPU), cambiando solo el dispositivo.
    python gen_xtts.py cuda:1
"""
import csv
import os
import shutil
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

DEV = sys.argv[1]
T = Path(os.environ["DH_TRABAJO"]) / "audio"
OUT = T / "clones" / "xtts"
OUT.mkdir(parents=True, exist_ok=True)
MAN = T / "clones" / "manifest_xtts.csv"
REPO, REV = "coqui/XTTS-v2", "6c2b0d75eae4b7047358e3b6bd9325f857d43f77"
encargos = sorted(csv.DictReader(open(T / "encargos.csv")), key=lambda e: (int(e["k"]), e["speaker"]))
# coqui-tts convierte model.pth (XttsConfig → dict) y lo vuelve a guardar al cargarlo: en la caché de
# Hugging Face el archivo puede ser de solo lectura, así que se carga desde una copia con permiso de escritura.
d = T.parent / "xtts-modelo"
if not (d / "listo").exists():
    shutil.copytree(snapshot_download(REPO, revision=REV, allow_patterns=["*.json", "*.pth"]), d, dirs_exist_ok=True)
    for f in d.iterdir():
        f.chmod(0o644)
    (d / "listo").touch()
cfg = XttsConfig()
cfg.load_json(f"{d}/config.json")
modelo = Xtts.init_from_config(cfg)
modelo.load_checkpoint(cfg, checkpoint_dir=d, use_deepspeed=False)
modelo.to(DEV).eval()
sr = modelo.config.audio.output_sample_rate
latentes = {}
with open(MAN, "w", newline="") as f:
    w = csv.DictWriter(f, ["archivo", "modelo", "speaker", "k", "duracion_s", "sr", "segundos_gpu"])
    w.writeheader()
    for i, e in enumerate(encargos):
        if e["ref_file"] not in latentes:
            latentes[e["ref_file"]] = modelo.get_conditioning_latents(audio_path=[e["ref_file"]])
        gpt, spk = latentes[e["ref_file"]]
        t0 = time.time()
        torch.manual_seed(int(e["k"]))
        with torch.inference_mode():
            y = modelo.inference(e["texto"], "es", gpt, spk)["wav"]
        y = y.cpu().numpy() if torch.is_tensor(y) else y
        nombre = OUT / f"xtts_{e['speaker']}_{e['k']}.wav"
        sf.write(nombre, y, sr)
        w.writerow(dict(archivo=str(nombre), modelo="xtts-v2", speaker=e["speaker"], k=e["k"],
                        duracion_s=round(len(y) / sr, 2), sr=sr, segundos_gpu=round(time.time() - t0, 2)))
        f.flush()
        print(f"xtts {i + 1}/{len(encargos)}: {len(y) / sr:.1f} s de audio en {time.time() - t0:.1f} s", flush=True)

# %%
# Copia a la salida lo generado (encargos, manifiestos y audios en FLAC) antes de evaluar.
import shutil as _sh

def guardar():
    audio = TRABAJO / "audio"
    for f in [audio / "encargos.csv", audio / "reales.csv", *sorted((audio / "clones").glob("manifest_*.csv"))]:
        if f.exists():
            _sh.copy(f, SALIDA / f.name)
    if GUARDAR_CLIPS:
        sh([PY["evaluacion"], "-c", f"""
import zipfile, io, soundfile as sf
from pathlib import Path
T = Path('{TRABAJO}/audio')
with zipfile.ZipFile('{SALIDA}/audios_flac.zip', 'w', zipfile.ZIP_STORED) as z:
    for carpeta in ('refs', 'clones/f5', 'clones/xtts', 'eval'):
        for f in sorted((T / carpeta).glob('*.wav')):
            if carpeta == 'eval' and not f.name.startswith('real_'):
                continue
            x, sr = sf.read(f)
            b = io.BytesIO(); sf.write(b, x, sr, format='FLAC')
            z.writestr(f'{{carpeta}}/{{f.stem}}.flac', b.getvalue())
print('zip listo')
"""])

# %%
# Generación: F5 en cuda:0 y XTTS en cuda:1 en paralelo (con una sola GPU, una tras otra).
def lanzar(py, script, dispositivo, log):
    return subprocess.Popen([py, f"{TRABAJO}/scripts/{script}", dispositivo],
                            stdout=open(log, "w"), stderr=subprocess.STDOUT)

t0 = time.time()
trabajos = [(PY["f5"], "gen_f5.py", "cuda:0", TRABAJO / "gen_f5.log"),
            (PY["xtts"], "gen_xtts.py", "cuda:1" if N_GPUS > 1 else "cuda:0", TRABAJO / "gen_xtts.log")]
tandas = [trabajos] if N_GPUS > 1 else [[t] for t in trabajos]
for tanda in tandas:
    procs = [(t, lanzar(*t)) for t in tanda]
    while any(p.poll() is None for _, p in procs):
        time.sleep(60)
        for t, _ in procs:
            ult = [l for l in open(t[3]).read().splitlines() if l.strip()]
            print(f"[{(time.time() - t0) / 60:4.0f} min] {ult[-1][:110] if ult else '...'}", flush=True)
    for t, p in procs:
        if p.returncode != 0:
            print(open(t[3]).read()[-4000:])
            guardar()
            raise RuntimeError(f"falló {t[1]}")
print(f"generación: {(time.time() - t0) / 60:.1f} min")
guardar()

# %%writefile /tmp/dh/scripts/evaluar_audio.py
"""Evaluación del detector de voz de DeepHolmes frente a los clones, sin reajuste.

construir: normaliza los clones igual que los reales (vv_largos.procesar_sin_recorte).
puntuar:   canales limpio, Opus 12k y AMR+5 % (dflab.channels) con las ventanas de la app, y nota de
           voz de WhatsApp simulada pasando el .ogg por el Analizador completo de la app.
informe:   tablas en resultados_audio/audio_informe.md.
"""
import io
import json
import os
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

T = Path(os.environ["DH_TRABAJO"]) / "audio"
S = Path(os.environ["DH_SALIDA"])
REPO = Path(os.environ["DH_REPO"])
EVAL = T / "eval"
VENTANAS = S / "audio_ventanas.csv"
WHATSAPP = S / "audio_whatsapp.csv"
CANALES = ["clean", "opus_voice:bitrate=12000", "amr_nb+loss=5"]   # = vv_largos.CANALES
GRUPOS = {"real_mls": "reales (MLS)", "clon_f5-tts-spanish": "F5-TTS (F5-Spanish)", "clon_xtts-v2": "XTTS-v2"}


def construir():
    import vv_construir as VC
    import vv_largos as VL
    VC.OUT = EVAL
    filas = pd.read_csv(T / "reales.csv").to_dict("records")
    split = pd.read_csv(T / "encargos.csv").groupby("speaker").split.first().to_dict()
    for m in ("f5", "xtts"):
        for r in pd.read_csv(T / "clones" / f"manifest_{m}.csv").itertuples():
            x, sr = sf.read(r.archivo, dtype="float32")
            x = x.mean(axis=1) if x.ndim > 1 else x
            n = f"fake_{Path(r.archivo).name}"
            if VL.procesar_sin_recorte(x, sr, n):
                filas.append(dict(filename=n, label=1, gen=f"clon_{r.modelo}", speaker=str(r.speaker),
                                  split=split[r.speaker], id=""))
    m = pd.DataFrame(filas)
    m.to_csv(S / "audio_manifest.csv", index=False)
    print(m.groupby("gen").size().to_string(), flush=True)


def _detector():
    import torch
    from dflab.detectors_ssl import TorchDetector
    from dflab.app.analizador import ventanas
    from dflab.channels import load_audio
    from en_gpu import EnGPU, comparar
    det = TorchDetector("tropa-voice-mini", 4)
    m = pd.read_csv(S / "audio_manifest.csv")
    prueba = [ventanas(load_audio(str(EVAL / f))) for f in m.groupby("gen").head(3).filename]
    cpu = np.concatenate([det.score(v)[0] for v in prueba])
    det.net = EnGPU(det.net, os.environ.get("DH_DISPOSITIVO", "cuda:0"))
    gpu = np.concatenate([det.score(v)[0] for v in prueba])
    (S / "audio_cpu_vs_gpu.txt").write_text(f"{comparar('tropa-voice-mini', cpu, gpu):.3e}\n")
    torch.set_num_threads(4)
    return det, m


def puntuar():
    from dflab.app.analizador import Analizador, ventanas
    from dflab.channels import apply_chain, load_audio
    import vv_whatsapp_simulado as WS
    det, m = _detector()
    hechos = set(pd.read_csv(VENTANAS).channel) if VENTANAS.exists() else set()
    for ch in CANALES:
        if ch in hechos:
            continue
        filas = []
        for r in m.itertuples():
            x = apply_chain(load_audio(str(EVAL / r.filename)), ch, seed=zlib.crc32(r.filename.encode()) % 2**31)
            fs, _ = det.score(ventanas(x))
            filas += [dict(channel=ch, filename=r.filename, label=r.label, gen=r.gen, speaker=r.speaker,
                           split=r.split, ventana=i, dur_s=len(x) / 16000, fake_score=float(s))
                      for i, s in enumerate(fs)]
        pd.DataFrame(filas).to_csv(VENTANAS, mode="a", header=not VENTANAS.exists(), index=False)
        print(ch, len(m), "archivos", flush=True)

    class Captura(Analizador):
        def _probabilidades(self, pista, cfg, entrada):
            self.ultimo = super()._probabilidades(pista, cfg, entrada)
            return self.ultimo

    an = Captura(json.loads((REPO / "config" / "umbrales.json").read_text()), {"tropa-voice-mini": det})
    filas = []
    with tempfile.TemporaryDirectory() as tmp:
        for r in m.itertuples():
            ogg = Path(tmp) / (Path(r.filename).stem + ".ogg")
            WS.a_whatsapp(EVAL / r.filename, ogg)
            an.ultimo = (float("nan"),)
            res = an.analizar(ogg)
            filas.append(dict(channel="whatsapp_opus_18.5k", filename=r.filename, label=r.label, gen=r.gen,
                              speaker=r.speaker, split=r.split, veredicto=res.veredicto, p=an.ultimo[0]))
            ogg.unlink()
    pd.DataFrame(filas).to_csv(WHATSAPP, index=False)
    print("whatsapp", len(filas), "archivos", flush=True)


def _wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def _pct(mask):
    k, n = int(np.sum(mask)), len(mask)
    lo, hi = _wilson(k, n)
    return f"{100 * k / n:.1f} % ({k}/{n}; IC95 {100 * lo:.1f}–{100 * hi:.1f})" if n else "—"


def informe():
    from dflab import metrics
    from dflab.app.calibrate import platt
    ab = tuple(json.loads((REPO / "config/umbrales.json").read_text())["voz"]["platt"]["tropa-voice-mini"])
    v = pd.read_csv(VENTANAS)
    v["p"] = platt(v.fake_score.to_numpy(), ab)
    a = v.groupby(["channel", "filename", "label", "gen", "speaker", "split"], as_index=False).agg(
        p=("p", "mean"), s=("fake_score", "mean"))
    w = pd.read_csv(WHATSAPP).assign(s=lambda x: x.p)
    a = pd.concat([a, w[a.columns]], ignore_index=True)
    canales = CANALES + ["whatsapp_opus_18.5k"]
    man = pd.read_csv(S / "audio_manifest.csv")
    n_h = man.speaker.nunique()
    md = ["# Parte 1 · Audio: clonación moderna frente al detector de voz de DeepHolmes", "",
          f"{n_h} hablantes de MLS español ({man.groupby('split').speaker.nunique().to_dict()}); "
          f"por modelo {', '.join(f'{GRUPOS[g]} {n}' for g, n in man.gen.value_counts().sort_index().items())} audios. "
          "Detector `tropa-voice-mini`, regla de la app: media de Platt sobre ventanas de 4 s con paso de 2 s "
          "en los primeros 30 s, «generado» si p ≥ 0,5. **Sin reajuste.** IC95 de Wilson. "
          f"Diferencia máxima CPU-GPU en los puntajes: {(S / 'audio_cpu_vs_gpu.txt').read_text().strip()}.", "",
          "## Marcados «generado» por canal", "",
          "| Canal | Grupo | Marcados «generado» | AUROC frente a reales |", "|---|---|---|---|"]
    for ch in canales:
        b = a[(a.channel == ch) & (a.label == 0)]
        md.append(f"| {ch} | {GRUPOS['real_mls']} (falsos positivos) | {_pct(b.p >= 0.5)} | — |")
        for g in ("clon_f5-tts-spanish", "clon_xtts-v2"):
            x = a[(a.channel == ch) & (a.gen == g)]
            au = metrics.auroc(np.r_[np.ones(len(x)), np.zeros(len(b))], np.r_[x.s, b.s]) if len(x) else float("nan")
            md.append(f"| {ch} | {GRUPOS[g]} | {_pct(x.p >= 0.5)} | {au:.3f} |")
    md += ["", "WhatsApp simulado (veredicto completo de la app, incluye «duda»):", "",
           "| Grupo | real | duda | generado |", "|---|---|---|---|"]
    for g, x in w.groupby("gen"):
        c = x.veredicto.value_counts()
        md.append(f"| {GRUPOS[g]} | {c.get('real', 0)} | {c.get('duda', 0)} | {c.get('generado', 0)} |")
    md += ["", "## Por origen del hablante (falsos positivos en reales / clones detectados)", "",
           "Los hablantes de `9h` vienen de train de MLS; si el detector hubiera visto MLS al entrenar, se notaría aquí.", "",
           "| Canal | Origen | Reales marcados «generado» | Clones marcados «generado» |", "|---|---|---|---|"]
    for ch in canales:
        for sp in ("test", "dev", "9h"):
            x = a[(a.channel == ch) & (a.split == sp)]
            if len(x):
                md.append(f"| {ch} | {sp} | {_pct(x[x.label == 0].p >= 0.5)} | {_pct(x[x.label == 1].p >= 0.5)} |")
    pasan = a[(a.label == 1) & (a.p < 0.5)]
    md += ["", "## Clones que pasan por reales", ""]
    if pasan.empty:
        md.append("Ninguno, en ningún canal.")
    else:
        md += ["| Canal | Grupo | Hablante | Archivo | p |", "|---|---|---|---|---|"]
        md += [f"| {r.channel} | {GRUPOS[r.gen]} | {r.speaker} | {r.filename} | {r.p:.3f} |" for r in pasan.itertuples()]
    c = a[(a.channel == "clean") & (a.label == 1)]
    md += ["", "## Puntaje crudo en limpio (media de ventanas)", ""]
    md += [f"- {GRUPOS[g]}: media {x.s.mean():.2f}, mínimo {x.s.min():.2f}, máximo {x.s.max():.2f}" for g, x in c.groupby("gen")]
    r0 = a[(a.channel == "clean") & (a.label == 0)]
    md.append(f"- {GRUPOS['real_mls']}: media {r0.s.mean():.2f}, máximo {r0.s.max():.2f}")
    md += ["", "Referencia local (2026-12-10, CPU): F5 24/24 y XTTS 60/60 detectados en limpio, Opus 12k y AMR+5 %; "
           "falsos positivos en reales 0 % / 0,6 % / 4,5 % (154 reales FLEURS+MLS); F5 con solo 24 clips de 20 hablantes."]
    txt = "\n".join(md) + "\n"
    (S / "audio_informe.md").write_text(txt)
    a.to_csv(S / "audio_por_archivo.csv", index=False)
    print(txt)


if __name__ == "__main__":
    {"construir": construir, "puntuar": puntuar, "informe": informe}[sys.argv[1]]()

# %%
t0 = time.time()
FALLO = SALIDA / "EVALUACION_FALLO.txt"
FALLO.unlink(missing_ok=True)
for paso in ("construir", "puntuar", "informe"):
    try:
        sh([PY["evaluacion"], f"{TRABAJO}/scripts/evaluar_audio.py", paso])
    except subprocess.CalledProcessError as e:   # no se relanza: la versión termina y conserva la salida
        FALLO.write_text(f"Falló el paso «{paso}» (código {e.returncode}). El error está en el log del notebook.\n")
        break
print(f"evaluación: {(time.time() - t0) / 60:.1f} min")

# %%
sh(f"ls -la {SALIDA}")
if FALLO.exists():
    print("*** LA EVALUACIÓN FALLÓ ***", FALLO.read_text(), "Los audios generados quedaron en la salida.")
else:
    print(open(SALIDA / "audio_informe.md").read())
