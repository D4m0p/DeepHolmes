# %% [markdown]
# # DeepHolmes · Parte 2: imagen
#
# 1. **Datos** (bytes originales, sin recodificar, revisiones fijas):
#    - *CommunityForensics-Eval* (`OwensLab`): 21 generadores y reales de RAISE, LAION, COCO, ImageNet y FFHQ; `POR_GRUPO_COMMFOR` imágenes por generador y otras tantas reales emparejadas.
#    - *Generadores de 2025* sin acceso restringido: Nano Banana (`bitmind`), Seedream 4.5 (`ash12321`, ~200 en total), y de `Rapidata/Imagen4_t2i_human_preference`: Imagen 4 Ultra, GPT-4o, FLUX 1.1 Pro, HiDream-I1, Reve Halfmoon, Grok Aurora y Frames; `POR_GENERADOR_MODERNO` por generador. Reales: las de CommunityForensics.
# 2. **Evaluación:** los dos detectores de DeepHolmes (`commfor384` oficial y `commfor_frontier`) en la GPU, en 10 canales (limpio, JPEG 95/75/50, WhatsApp, redes sociales, redimensionar, captura de pantalla, captura+JPEG, recorte). Cada imagen pasa por el canal una sola vez y alimenta a los dos detectores.
#    - Informe por detector con `dflab.eval_image report` (mismas tablas que la versión local).
#    - Veredicto completo de la app (Platt de `config/umbrales.json`, «duda» si los detectores se contradicen, corte 0,5), **sin reajuste**.
#
# **Antes de ejecutar:** *GPU T4 x2* (basta una) e *Internet → On*. `HF_TOKEN` opcional (acelera descargas).
# **Save Version → Save & Run All**: ~1 h 30 min. Salida: `resultados_imagen/`.

# %%
# Parámetros
POR_GRUPO_COMMFOR = 100       # por (etiqueta, generador): 21×100 generadas + 21×100 reales emparejadas
POR_GENERADOR_MODERNO = 150   # Seedream 4.5 tiene ~200 en total
CANALES = ["clean", "jpeg=95", "jpeg=75", "jpeg=50", "whatsapp", "social",
           "resize=512+jpeg=85", "screenshot", "screenshot_jpeg", "crop=10+jpeg=85"]

# @COMUN verificar

# @REQ evaluacion

# %%
# Entorno de evaluación (Python 3.14). ~5 min.
# @COMUN entornos
PY = crear_entornos({"evaluacion": "3.14"})
pesos_deepholmes(PY["evaluacion"])
SALIDA = Path("/kaggle/working/resultados_imagen")
SALIDA.mkdir(parents=True, exist_ok=True)
os.environ.update(DH_TRABAJO=str(TRABAJO), DH_SALIDA=str(SALIDA), DH_REPO=str(REPO),
                  DH_POR_COMMFOR=str(POR_GRUPO_COMMFOR), DH_POR_MODERNO=str(POR_GENERADOR_MODERNO),
                  DH_CANALES="|".join(CANALES))

# @COMUN gpu

# %%writefile /tmp/dh/scripts/datos_imagen.py
"""Muestras de imagen: CommunityForensics-Eval y generadores de 2025, en la estructura que espera
dflab.eval_image (REPO/data/images/<conjunto>/sample.csv, filename relativo a esa carpeta).

Misma lógica que scripts/index_commfor.py, sample_commfor.py y sample_modern.py de la versión local,
con revisiones fijas y más imágenes por grupo.
"""
import io
import json
import os
import re
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from PIL import Image

REPO = Path(os.environ["DH_REPO"])
IMG = REPO / "data" / "images"
POR_C, POR_M = int(os.environ["DH_POR_COMMFOR"]), int(os.environ["DH_POR_MODERNO"])
REV = {"commfor": "7d4a74a88d2cac93b513c0853bf92c260eaceea0", "nano": "9ea8da32a5be03f4946e6cb10c2d2f8e90f0a0a4",
       "seedream": "9adb0becc0de7ff618cee6b05a42d68acc1764a9", "rapidata": "fafed7fbfcae562e09d5714cc34c4effa7e18ec9"}
COLS = ["image_name", "format", "resolution", "model_name", "real_source", "subset", "label", "architecture"]
EXT = {"JPEG": "jpg", "PNG": "png", "TIFF": "tif", "WEBP": "webp", "GIF": "gif", "MPO": "jpg", "BMP": "bmp"}
RAPI = {"imagen-4.0-ultra-generate-exp-05-20": "imagen4_ultra", "4o-26-3-25": "gpt4o",
        "flux-1.1-pro": "flux_1.1_pro", "hidream-I1-full": "hidream_i1",
        "halfmoon-4-4-25": "reve_halfmoon", "aurora-20-1-25": "grok_aurora", "frames-23-1-25": "frames"}
fs = HfFileSystem()


def safe(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def mitad(f):
    return "cal" if zlib.crc32(f.encode()) % 2 == 0 else "test"


def commfor():
    out = IMG / "commfor"
    base = f"datasets/OwensLab/CommunityForensics-Eval@{REV['commfor']}/data"
    archivos = sorted(f for f in fs.ls(base, detail=False) if f.endswith(".parquet"))
    archivos = archivos[:int(os.environ.get("DH_MAX_PARQUETS", 0)) or None]   # solo para pruebas
    filas = []
    for i, f in enumerate(archivos):
        with fs.open(f, "rb", block_size=2**20) as fh:
            for j, r in enumerate(pq.ParquetFile(fh).read(columns=COLS).to_pylist()):
                filas.append({**r, "file": f, "row": j})
        if i % 50 == 0:
            print(f"índice {i}/{len(archivos)}", flush=True)
    grupos = defaultdict(list)
    for r in filas:
        grupos[(r["label"], r["model_name"])].append(r)
    rng = np.random.default_rng(0)
    elegidas = []
    for k in sorted(grupos, key=str):
        g = sorted(grupos[k], key=lambda r: (r["file"], r["row"]))
        elegidas += [g[i] for i in rng.permutation(len(g))[:POR_C]]
    recs, por_archivo = [], defaultdict(list)
    for r in elegidas:
        gen = r["model_name"] if r["label"] == 1 else f"real_{r['real_source']}"
        rel = f"{r['label']}/{safe(gen)}/{safe(Path(r['file']).name[:-8])}_{r['row']}_{safe(r['image_name'])}"
        rel = str(Path(rel).with_suffix("." + EXT.get(r["format"], "bin")))
        rec = {**r, "gen": gen, "paired_gen": r["model_name"], "filename": rel, "split": mitad(rel)}
        recs.append(rec)
        por_archivo[r["file"]].append(rec)
    for i, (f, items) in enumerate(sorted(por_archivo.items())):
        with fs.open(f, "rb", block_size=2**22) as fh:
            pf = pq.ParquetFile(fh)
            ini = np.cumsum([0] + [pf.metadata.row_group(j).num_rows for j in range(pf.num_row_groups)])
            pedir = defaultdict(list)
            for rec in items:
                pedir[int(np.searchsorted(ini, rec["row"], side="right") - 1)].append(rec)
            for rg, rr in pedir.items():
                col = pf.read_row_group(rg, columns=["image_data"]).column(0)
                for rec in rr:
                    p = out / rec["filename"]
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(col[rec["row"] - ini[rg]].as_py())
        if i % 25 == 0:
            print(f"imágenes {i}/{len(por_archivo)}", flush=True)
    s = pd.DataFrame(recs).drop(columns=["file", "row"])
    s.to_csv(out / "sample.csv", index=False)
    print("commfor:", s.groupby("label").size().to_dict(), flush=True)
    return s


def guardar(gen, nombre, datos):
    fmt = Image.open(io.BytesIO(datos)).format
    rel = f"1/{gen}/{nombre}.{EXT.get(fmt, 'bin')}"
    p = IMG / "modern" / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(datos)
    return rel


def moderno(reales):
    recs = []
    n = 0
    for f in sorted(fs.glob(f"datasets/bitmind/nano-banana@{REV['nano']}/data/*.parquet")):
        with fs.open(f, "rb") as fh:
            for r in pq.ParquetFile(fh).read(columns=["id", "image"]).to_pylist():
                recs.append(("nano_banana", guardar("nano_banana", f"nb_{r['id']}", r["image"]["bytes"])))
                n += 1
                if n >= POR_M:
                    break
        if n >= POR_M:
            break
    print("nano_banana", n, flush=True)
    sd = sorted(fs.glob(f"datasets/ash12321/seedream-4.5-generated-2k@{REV['seedream']}/*.png"))[:POR_M]
    for f in sd:
        with fs.open(f, "rb") as fh:
            recs.append(("seedream_4.5", guardar("seedream_4.5", "sd45_" + Path(f).stem, fh.read())))
    print("seedream_4.5", len(sd), flush=True)
    cuenta = {g: 0 for g in RAPI.values()}
    for f in sorted(fs.glob(f"datasets/Rapidata/Imagen4_t2i_human_preference@{REV['rapidata']}/data/*.parquet")):
        with fs.open(f, "rb", block_size=2**22) as fh:
            pf = pq.ParquetFile(fh)
            for rg in range(pf.num_row_groups):
                for j, r in enumerate(pf.read_row_group(rg, columns=["image1", "image2", "model1", "model2"]).to_pylist()):
                    for k in ("1", "2"):
                        g = RAPI.get(r["model" + k])
                        if g and cuenta[g] < POR_M:
                            cuenta[g] += 1
                            recs.append((g, guardar(g, f"rp_{Path(f).stem[-14:]}_{rg}_{j}_{k}", r["image" + k]["bytes"])))
        print(Path(f).name, cuenta, flush=True)
        if all(v >= POR_M for v in cuenta.values()):
            break
    fake = pd.DataFrame(recs, columns=["gen", "filename"]).assign(label=1)
    real = reales[reales.label == 0][["gen", "filename", "label"]].copy()
    real["filename"] = "../commfor/" + real.filename
    s = pd.concat([real, fake], ignore_index=True)
    s["split"] = s.filename.map(mitad)
    s.to_csv(IMG / "modern" / "sample.csv", index=False)
    print("modern:", s.groupby(["label", "gen"]).size().to_dict(), flush=True)


if __name__ == "__main__":
    moderno(commfor())

# %%
t0 = time.time()
sh([PY["evaluacion"], f"{TRABAJO}/scripts/datos_imagen.py"])
print(f"datos: {(time.time() - t0) / 60:.1f} min")
sh(f"du -sh {REPO}/data/images/*")

# %%writefile /tmp/dh/scripts/evaluar_imagen.py
"""Puntúa las dos muestras con los dos detectores de imagen de DeepHolmes, en la GPU.

Cada imagen única (las reales se comparten entre los dos conjuntos) pasa por cada canal una vez; el
preprocesamiento (lado corto a 440, recorte central 384, normalización ImageNet) es el mismo para los
dos detectores y se hace en 4 procesos. Escribe REPO/results/img_<modelo>_<conjunto>_scores.csv con
el formato de dflab.eval_image, para que `report` funcione igual que en la versión local.
"""
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from dflab.image_channels import apply_chain
from dflab.image_detectors import CommFor384, CommForFrontier
from en_gpu import EnGPU, comparar

REPO = Path(os.environ["DH_REPO"])
S = Path(os.environ["DH_SALIDA"])
IMG = REPO / "data" / "images"
CANALES = os.environ["DH_CANALES"].split("|")
DEV = os.environ.get("DH_DISPOSITIVO", "cuda:0")
Image.MAX_IMAGE_PIXELS = 200_000_000
_PRE = None


def _cargar(ruta):
    im = Image.open(ruta)
    im.seek(0)
    return im.convert("RGB")


def _preparar(tarea):
    """Canal + preprocesamiento de CommFor384.preprocess, en un proceso aparte."""
    global _PRE
    if _PRE is None:
        _PRE = CommFor384.__new__(CommFor384)
        from torchvision.transforms import v2 as T
        _PRE._tf = T.Compose([T.PILToTensor(), T.Resize(CommFor384.resize, antialias=True),
                              T.CenterCrop(CommFor384.crop), T.ToDtype(torch.float32, scale=True)])
    ruta, canal, semilla = tarea
    torch.set_num_threads(1)
    return _PRE.preprocess(apply_chain(_cargar(ruta), canal, seed=semilla)).numpy()


def main():
    muestras = {c: pd.read_csv(IMG / c / "sample.csv") for c in ("commfor", "modern")}
    unicas = sorted({str((IMG / c / f).resolve()) for c, m in muestras.items() for f in m.filename})
    clave = {str((IMG / c / f).resolve()): f for c, m in muestras.items() for f in m.filename}
    print(len(unicas), "imágenes únicas", flush=True)
    pool = Pool(4)   # antes de tocar la GPU: los procesos hijos solo usan la CPU
    dets = {"commfor384": CommFor384(threads=4), "commfor_frontier": CommForFrontier(threads=4)}

    # Comprobaciones: el preprocesamiento en procesos aparte y la GPU reproducen los puntajes de CPU
    prueba = unicas[:: max(1, len(unicas) // 8)][:8]
    ims = [_cargar(r) for r in prueba]
    cpu = {n: d.logits(ims) for n, d in dets.items()}
    for d in dets.values():
        d.vit = EnGPU(d.vit, DEV)
    x = torch.from_numpy(np.stack([_preparar((r, "clean", 0)) for r in prueba]))
    with torch.inference_mode():
        dif = {n: comparar(n, cpu[n], d.vit(x).squeeze(1).numpy()) for n, d in dets.items()}
    (S / "imagen_cpu_vs_gpu.txt").write_text(" ".join(f"{n}={v:.3e}" for n, v in dif.items()) + "\n")

    puntajes = {n: {} for n in dets}
    with pool:
        for ch in CANALES:
            t0 = time.time()
            tareas = [(r, ch, zlib.crc32(clave[r].encode()) % 2**31) for r in unicas]
            for i in range(0, len(tareas), 64):
                lote = torch.from_numpy(np.stack(pool.map(_preparar, tareas[i:i + 64], chunksize=4)))
                with torch.inference_mode():
                    for n, d in dets.items():
                        for (r, _, _), v in zip(tareas[i:i + 64], d.vit(lote).squeeze(1).numpy()):
                            puntajes[n][(ch, r)] = float(v)
            print(f"[{ch}] {time.time() - t0:.0f} s", flush=True)

    (REPO / "results").mkdir(exist_ok=True)
    for c, m in muestras.items():
        rutas = [str((IMG / c / f).resolve()) for f in m.filename]
        for n, d in dets.items():
            partes = []
            for ch in CANALES:
                df = m[["filename", "label", "gen", "split"]].copy()
                df.insert(0, "channel", ch)
                df.insert(0, "model", n)
                logit = np.array([puntajes[n][(ch, r)] for r in rutas])
                df["fake_score"], df["p_fake"] = logit, 1 / (1 + np.exp(-(logit + d.bias)))
                df["thr_decision"] = getattr(d, "threshold", 0.5)
                partes.append(df)
            pd.concat(partes).to_csv(REPO / "results" / f"img_{n}_{c}_scores.csv", index=False)


if __name__ == "__main__":
    main()

# %%writefile /tmp/dh/scripts/informe_imagen.py
"""Veredicto completo de la app sobre los puntajes guardados (sin reajuste) e informe."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from dflab.app.calibrate import _desacuerdo, platt

REPO = Path(os.environ["DH_REPO"])
S = Path(os.environ["DH_SALIDA"])
cfg = json.loads((REPO / "config" / "umbrales.json").read_text())["imagen"]


def veredictos(c):
    a = pd.read_csv(REPO / "results" / f"img_commfor384_{c}_scores.csv")
    b = pd.read_csv(REPO / "results" / f"img_commfor_frontier_{c}_scores.csv")
    m = a.merge(b[["channel", "filename", "fake_score"]], on=["channel", "filename"], suffixes=("_384", "_fr"))
    p1 = platt(m.fake_score_384.to_numpy(), tuple(cfg["platt"]["commfor384"]))
    p2 = platt(m.fake_score_fr.to_numpy(), tuple(cfg["platt"]["commfor_frontier"]))
    media = (p1 + p2) / 2
    m["veredicto"] = np.where(_desacuerdo(p1, p2), "duda", np.where(media >= cfg["high"], "generado", "real"))
    m["p_app"] = media
    return m


md = ["# Parte 2 · Imagen: veredicto completo de la app (sin reajuste)", "",
      "Platt de `config/umbrales.json`; «duda» si los detectores quedan en lados opuestos de 0,5 con más de 0,3 "
      "de diferencia; si no, «generado» si la media ≥ 0,5. Porcentajes sobre todas las imágenes (cal + test). "
      f"Diferencia CPU-GPU: {(S / 'imagen_cpu_vs_gpu.txt').read_text().strip()}.", ""]
for c, titulo in (("commfor", "CommunityForensics-Eval"), ("modern", "Generadores de 2025")):
    m = veredictos(c)
    m.to_csv(S / f"imagen_veredictos_{c}.csv", index=False)
    md += [f"## {titulo}", "", "| Canal | Reales: «generado» (falso positivo) | Reales: «duda» | "
           "Generadas: «generado» | Generadas: «real» (se escapan) | Generadas: «duda» |", "|---|---|---|---|---|---|"]
    for ch, g in m.groupby("channel", sort=False):
        r, f = g[g.label == 0].veredicto, g[g.label == 1].veredicto
        md.append(f"| {ch} | {100 * (r == 'generado').mean():.1f} % | {100 * (r == 'duda').mean():.1f} % | "
                  f"{100 * (f == 'generado').mean():.1f} % | {100 * (f == 'real').mean():.1f} % | "
                  f"{100 * (f == 'duda').mean():.1f} % |")
    md += ["", f"Por fuente o generador, canal `jpeg=95` (n por grupo; % «generado»):", ""]
    g = m[m.channel == "jpeg=95"]
    for (lab, gen), x in g.groupby(["label", "gen"]):
        md.append(f"- {'real' if lab == 0 else 'generada'} · {gen}: n={len(x)}, «generado» {100 * (x.veredicto == 'generado').mean():.1f} %, "
                  f"«duda» {100 * (x.veredicto == 'duda').mean():.1f} %")
    md.append("")
txt = "\n".join(md) + "\n"
(S / "imagen_app_informe.md").write_text(txt)
print(txt)

# %%
t0 = time.time()
sh([PY["evaluacion"], f"{TRABAJO}/scripts/evaluar_imagen.py"])
print(f"puntuación: {(time.time() - t0) / 60:.1f} min")
for modelo in ("commfor384", "commfor_frontier"):
    for conjunto in ("commfor", "modern"):
        try:
            sh([PY["evaluacion"], "-m", "dflab.eval_image", "report", "--model", modelo, "--dataset", conjunto],
               cwd=REPO, stdout=subprocess.DEVNULL)
            shutil.copy(REPO / "results" / f"img_{modelo}_{conjunto}_report.md", SALIDA)
        except subprocess.CalledProcessError:
            print(f"AVISO: falló el informe de {modelo} / {conjunto}; los puntajes se guardan igual")
        shutil.copy(REPO / "results" / f"img_{modelo}_{conjunto}_scores.csv", SALIDA)
sh([PY["evaluacion"], f"{TRABAJO}/scripts/informe_imagen.py"])
for c in ("commfor", "modern"):
    shutil.copy(REPO / "data" / "images" / c / "sample.csv", SALIDA / f"muestra_{c}.csv")
sh(f"ls -la {SALIDA}")
