# %% [markdown]
# # DeepHolmes · Parte 3: video (DF26)
#
# 1. **Datos:** DF26 completo (2.691 videos de ~5 s a 1280×720, 3,4 GB): 271 reales y 2.420 falsos de 10 generadores (abiertos: Hunyuan 1.5, LTX 2.3, Wan 2.2 I2V/T2V; comerciales: Grok Imagine, Kling 3.0, Veo 3.1, Wan 2.6). En local solo se evaluó una submuestra de 400.
# 2. **Evaluación:** los detectores de imagen de DeepHolmes sobre `FOTOGRAMAS` fotogramas por video, en la GPU, con el video limpio y recomprimido como lo haría WhatsApp (aproximación: 480p, H.264 ~1 Mbps).
#
# **El punto débil conocido:** en local, el 24 % de los videos reales salía «generado». Este notebook lo mide con los 271 reales (IC más estrecho), por escenario, con varias formas de agregar fotogramas, y prueba un umbral reajustado **solo con reales y generadores abiertos**, que la licencia permite.
#
# **Licencia de DF26 (solo evaluación):** prohíbe entrenar, calibrar, fijar umbrales o elegir modelos con los generadores **comerciales**, y redistribuir el conjunto. Aquí los comerciales solo se evalúan, ningún video ni fotograma se copia a la salida y el notebook debe quedar **privado**.
#
# **Antes de ejecutar:** *GPU T4 x2* (basta una), *Internet → On* y el secreto **`HF_TOKEN`** de la cuenta que aceptó los términos de `DF26/DF26` (D4m0p).
# **Save Version → Save & Run All**: ~1 h 30 min. Salida: `resultados_video/`.

# %%
# Parámetros
TODOS_LOS_VIDEOS = True       # False = submuestra de SUBMUESTRA_POR_GENERADOR por generador (y 100 reales)
SUBMUESTRA_POR_GENERADOR = 30
FOTOGRAMAS = 16               # equiespaciados; también se informa la media de 4 de ellos
CANALES = {                   # nombre: argumentos de ffmpeg para recomprimir (None = original)
    "clean": None,
    "whatsapp_aprox": ["-vf", "scale=-2:480", "-c:v", "libx264", "-preset", "veryfast", "-profile:v", "main",
                       "-b:v", "1000k", "-maxrate", "1200k", "-bufsize", "2000k", "-an"],
}
NECESITA_TOKEN = True

# @COMUN verificar

# @REQ evaluacion

# %%
# Entorno de evaluación (Python 3.14). ~5 min.
# @COMUN entornos
PY = crear_entornos({"evaluacion": "3.14"})
pesos_deepholmes(PY["evaluacion"])
ffmpeg_completo(PY["evaluacion"])
SALIDA = Path("/kaggle/working/resultados_video")
SALIDA.mkdir(parents=True, exist_ok=True)
import json as _json
os.environ.update(DH_TRABAJO=str(TRABAJO), DH_SALIDA=str(SALIDA), DH_REPO=str(REPO),
                  DH_TODOS="1" if TODOS_LOS_VIDEOS else "0", DH_POR_GEN=str(SUBMUESTRA_POR_GENERADOR),
                  DH_FOTOGRAMAS=str(FOTOGRAMAS), DH_CANALES=_json.dumps(CANALES))

# @COMUN gpu

# %%writefile /tmp/dh/scripts/datos_df26.py
"""Baja DF26 (revisión fija) a /tmp/dh/df26; con DH_TODOS=0, la misma submuestra estratificada
que scripts/df26_submuestra.py (semilla 0, reales repartidos por escenario)."""
import os
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

D = Path(os.environ["DH_TRABAJO"]) / "df26"
REV = "a0f2408b74048faf13b1a26e05be768789a2a29e"
for f in ("metadata/videos.csv", "LICENSE.md", "README.md"):
    hf_hub_download("DF26/DF26", f, repo_type="dataset", revision=REV, local_dir=D)
v = pd.read_csv(D / "metadata" / "videos.csv")
if os.environ["DH_TODOS"] != "1":
    n = int(os.environ["DH_POR_GEN"])

    def por_escenario(g, k):
        parte = k // g.scenario.nunique() + 1
        s = pd.concat([x.sample(min(len(x), parte), random_state=0) for _, x in g.groupby("scenario")])
        return s.sample(min(len(s), k), random_state=0)

    v = pd.concat([por_escenario(g, 100 if gen == "real" else n) for gen, g in v.groupby("generator")])
v.to_csv(D / "muestra.csv", index=False)
print(v.groupby("generator").size().to_string(), f"\n{len(v)} videos, {v.file_size_bytes.sum() / 1e9:.2f} GB", flush=True)
snapshot_download("DF26/DF26", repo_type="dataset", revision=REV, local_dir=D,
                  allow_patterns=list(v.video_path), max_workers=16)
faltan = [p for p in v.video_path if not (D / p).exists()]
assert not faltan, f"faltan {len(faltan)} videos"

# %%
t0 = time.time()
sh([PY["evaluacion"], f"{TRABAJO}/scripts/datos_df26.py"])
print(f"descarga: {(time.time() - t0) / 60:.1f} min")

# %%writefile /tmp/dh/scripts/evaluar_df26.py
"""Fotogramas de cada video (limpio y recomprimido) puntuados por commfor384 y commfor_frontier en la GPU.

Por video y canal, en 4 procesos: recomprimir (si toca), extraer FOTOGRAMAS fotogramas equiespaciados
(posición (i + 0,5)/N de la duración), aplicar el preprocesamiento de CommFor384 y borrar los temporales.
Nada de DF26 se escribe en la salida: solo puntajes por video.
"""
import json
import os
import shutil
import subprocess
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

D = Path(os.environ["DH_TRABAJO"]) / "df26"
S = Path(os.environ["DH_SALIDA"])
N = int(os.environ["DH_FOTOGRAMAS"])
CANALES = json.loads(os.environ["DH_CANALES"])
DEV = os.environ.get("DH_DISPOSITIVO", "cuda:0")
_PRE = None


def _ffmpeg():
    import static_ffmpeg
    static_ffmpeg.add_paths()
    return shutil.which("ffmpeg")


def _preparar(tarea):
    global _PRE
    from dflab.image_detectors import CommFor384
    if _PRE is None:
        from torchvision.transforms import v2 as T
        _PRE = CommFor384.__new__(CommFor384)
        _PRE._tf = T.Compose([T.PILToTensor(), T.Resize(CommFor384.resize, antialias=True),
                              T.CenterCrop(CommFor384.crop), T.ToDtype(torch.float32, scale=True)])
        torch.set_num_threads(1)
    video, canal, dur = tarea
    ff = _ffmpeg()
    with tempfile.TemporaryDirectory(dir=os.environ["DH_TRABAJO"]) as tmp:
        fuente = D / video
        if CANALES[canal] is not None:
            fuente = Path(tmp) / "recomprimido.mp4"
            subprocess.run([ff, "-v", "error", "-y", "-i", str(D / video), *CANALES[canal], str(fuente)],
                           check=True, timeout=600)
        out = []
        for i in range(N):
            png = Path(tmp) / f"f{i:02d}.png"
            subprocess.run([ff, "-v", "error", "-y", "-ss", f"{(i + 0.5) / N * dur:.3f}", "-i", str(fuente),
                            "-frames:v", "1", str(png)], check=True, timeout=120)
            out.append(_PRE.preprocess(Image.open(png).convert("RGB")).numpy())
    return np.stack(out)


def main():
    from dflab.image_detectors import CommFor384, CommForFrontier
    from en_gpu import EnGPU, comparar
    m = pd.read_csv(D / "muestra.csv")
    pool = Pool(4)
    dets = {"commfor384": CommFor384(threads=4), "commfor_frontier": CommForFrontier(threads=4)}
    # Comprobación CPU frente a GPU con los fotogramas de 2 videos
    x = torch.from_numpy(np.concatenate([_preparar((r.video_path, "clean", r.duration_sec))
                                         for r in m.head(2).itertuples()]))
    with torch.inference_mode():
        cpu = {n: d.vit(x).squeeze(1).numpy() for n, d in dets.items()}
    for d in dets.values():
        d.vit = EnGPU(d.vit, DEV)
    with torch.inference_mode():
        dif = {n: comparar(n, cpu[n], d.vit(x).squeeze(1).numpy()) for n, d in dets.items()}
    (S / "video_cpu_vs_gpu.txt").write_text(" ".join(f"{n}={v:.3e}" for n, v in dif.items()) + "\n")

    filas = []
    with pool:
        for canal in CANALES:
            t0 = time.time()
            tareas = [(r.video_path, canal, r.duration_sec) for r in m.itertuples()]
            for k, fot in enumerate(pool.imap(_preparar, tareas, chunksize=2)):
                lote = torch.from_numpy(fot)
                with torch.inference_mode():
                    sc = {n: d.vit(lote).squeeze(1).numpy() for n, d in dets.items()}
                r = m.iloc[k]
                for i in range(len(fot)):
                    filas.append(dict(canal=canal, video_path=r.video_path, clip_id=r.clip_id, label=r.label,
                                      scenario=r.scenario, generator=r.generator, access=r.generator_access,
                                      fotograma=i, commfor384=float(sc["commfor384"][i]),
                                      commfor_frontier=float(sc["commfor_frontier"][i])))
                if (k + 1) % 250 == 0:
                    print(f"[{canal}] {k + 1}/{len(m)} videos, {time.time() - t0:.0f} s", flush=True)
            print(f"[{canal}] listo en {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(filas).to_csv(S / "video_puntajes_por_fotograma.csv", index=False)


if __name__ == "__main__":
    main()

# %%writefile /tmp/dh/scripts/informe_df26.py
"""Informe de DF26: regla de la app sin reajuste, formas de agregar fotogramas y umbral reajustado
SOLO con reales y generadores abiertos (permitido por la licencia), medido en la otra mitad."""
import json
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from dflab import metrics
from dflab.app.calibrate import _desacuerdo, platt

S = Path(os.environ["DH_SALIDA"])
REPO = Path(os.environ["DH_REPO"])
N = int(os.environ["DH_FOTOGRAMAS"])
cfg = json.loads((REPO / "config" / "umbrales.json").read_text())["imagen"]
f = pd.read_csv(S / "video_puntajes_por_fotograma.csv")
f["access"] = f.access.fillna("n/a")
f["p1"] = platt(f.commfor384.to_numpy(), tuple(cfg["platt"]["commfor384"]))
f["p2"] = platt(f.commfor_frontier.to_numpy(), tuple(cfg["platt"]["commfor_frontier"]))
f["p"] = (f.p1 + f.p2) / 2
CUATRO = [round((j + 0.5) * N / 4 - 0.5) for j in range(4)]   # los 4 fotogramas más cercanos a 1/8, 3/8, 5/8, 7/8
claves = ["canal", "video_path", "clip_id", "label", "scenario", "generator", "access"]


def agregar(x, como):
    g = x.groupby(claves, as_index=False)
    if como == "media 4":
        return x[x.fotograma.isin(CUATRO)].groupby(claves, as_index=False)[["p1", "p2", "p"]].mean()
    return getattr(g[["p1", "p2", "p"]], {"media": "mean", "mediana": "median", "máximo": "max"}[como])()


def wilson(k, n, z=1.96):
    p = k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * max(0, c - h), 100 * min(1, c + h)


def pct(mask):
    k, n = int(np.sum(mask)), len(mask)
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f} % ({k}/{n}; IC95 {lo:.1f}–{hi:.1f})"


def auroc(real, fake, col="p"):
    return metrics.auroc(np.r_[np.zeros(len(real)), np.ones(len(fake))], np.r_[real[col], fake[col]])


v = agregar(f, "media")
v["veredicto"] = np.where(_desacuerdo(v.p1, v.p2), "duda", np.where(v.p >= cfg["high"], "generado", "real"))
v.to_csv(S / "video_puntajes_por_video.csv", index=False)
md = ["# Parte 3 · Video: DF26 con los detectores de imagen de DeepHolmes", "",
      f"{v[v.canal == 'clean'].label.value_counts().to_dict()} videos; {N} fotogramas por video; p = media de Platt "
      "de `config/umbrales.json` (commfor384 y commfor_frontier) promediada por video; «generado» si p ≥ 0,5. "
      f"Diferencia CPU-GPU: {(S / 'video_cpu_vs_gpu.txt').read_text().strip()}. "
      "Referencia local (400 videos, 4 fotogramas): 24 % de falsos positivos en reales; AUROC 0,78 abiertos y 0,91 comerciales.", "",
      "## 1. Regla de la app, sin reajuste", "",
      "| Canal | Grupo | n | Marcados «generado» | «duda» (app completa) | AUROC frente a reales |", "|---|---|---|---|---|---|"]
for canal, x in v.groupby("canal", sort=False):
    real = x[x.label == "real"]
    md.append(f"| {canal} | reales (falsos positivos) | {len(real)} | {pct(real.p >= 0.5)} | "
              f"{100 * (real.veredicto == 'duda').mean():.1f} % | — |")
    for sc, r in real.groupby("scenario"):
        md.append(f"| {canal} | reales · {sc} | {len(r)} | {pct(r.p >= 0.5)} | {100 * (r.veredicto == 'duda').mean():.1f} % | — |")
    for acc in ("open", "closed"):
        fk = x[(x.label == "fake") & (x.access == acc)]
        md.append(f"| {canal} | TODOS {acc} | {len(fk)} | {pct(fk.p >= 0.5)} | {100 * (fk.veredicto == 'duda').mean():.1f} % | {auroc(real, fk):.3f} |")
    for (acc, gen), fk in x[x.label == "fake"].groupby(["access", "generator"]):
        md.append(f"| {canal} | {gen} ({acc}) | {len(fk)} | {pct(fk.p >= 0.5)} | {100 * (fk.veredicto == 'duda').mean():.1f} % | {auroc(real, fk):.3f} |")

md += ["", "## 2. Formas de agregar los fotogramas (canal limpio)", "",
       "| Agregación | Reales «generado» | Abiertos «generado» | Comerciales «generado» | AUROC abiertos | AUROC comerciales |",
       "|---|---|---|---|---|---|"]
for como in ("media", "media 4", "mediana", "máximo"):
    x = agregar(f[f.canal == "clean"], como)
    real = x[x.label == "real"]
    ab, ce = x[(x.label == "fake") & (x.access == "open")], x[(x.label == "fake") & (x.access == "closed")]
    md.append(f"| {como} | {pct(real.p >= 0.5)} | {pct(ab.p >= 0.5)} | {pct(ce.p >= 0.5)} | {auroc(real, ab):.3f} | {auroc(real, ce):.3f} |")

md += ["", "## 3. Umbral reajustado (permitido por la licencia)", "",
       "Mitades por crc32 del `clip_id`. El umbral se fija en la mitad *cal* usando **solo reales y generadores abiertos**: "
       "el menor corte que deja como mucho un 5 % de reales marcados «generado». Se mide en la mitad *test*; los comerciales "
       "solo se evalúan.", ""]
for canal, x in v.groupby("canal", sort=False):
    x = x.assign(mitad=["cal" if zlib.crc32(c.encode()) % 2 == 0 else "test" for c in x.clip_id])
    cal = x[(x.mitad == "cal") & ((x.label == "real") | (x.access == "open"))]
    corte = float(np.quantile(cal[cal.label == "real"].p, 0.95))
    t = x[x.mitad == "test"]
    real = t[t.label == "real"]
    md += [f"**{canal}**: corte = {corte:.3f}", "", "| Grupo (mitad test) | n | Marcados «generado» |", "|---|---|---|",
           f"| reales | {len(real)} | {pct(real.p >= corte)} |"]
    for (acc, gen), fk in t[t.label == "fake"].groupby(["access", "generator"]):
        md.append(f"| {gen} ({acc}) | {len(fk)} | {pct(fk.p >= corte)} |")
    md.append("")
txt = "\n".join(md) + "\n"
(S / "video_informe.md").write_text(txt)
print(txt)

# %%
t0 = time.time()
sh([PY["evaluacion"], f"{TRABAJO}/scripts/evaluar_df26.py"])
print(f"puntuación: {(time.time() - t0) / 60:.1f} min")
sh([PY["evaluacion"], f"{TRABAJO}/scripts/informe_df26.py"])
sh(f"ls -la {SALIDA}")
