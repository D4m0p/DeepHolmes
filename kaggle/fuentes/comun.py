# Celdas comunes a los tres notebooks. construir.py las inserta donde aparece «# @COMUN <nombre>».

# @@ verificar
# %%
# Comprobaciones: GPU, internet, disco y secreto de Hugging Face.
import os, shutil, subprocess, sys, time
from pathlib import Path

TRABAJO = Path("/tmp/dh")          # datos y entornos (no se guardan en la salida del notebook)
if not TRABAJO.exists():
    # /tmp/dh vive en el disco con más espacio libre (si no es /tmp, queda como enlace)
    lugares = [Path(p) for p in ("/tmp", "/kaggle/temp", "/kaggle/tmp") if Path(p).is_dir()]
    mejor = max(lugares, key=lambda p: shutil.disk_usage(p).free)
    if mejor != Path("/tmp"):
        (mejor / "dh").mkdir(exist_ok=True)
        TRABAJO.symlink_to(mejor / "dh")
TRABAJO.mkdir(parents=True, exist_ok=True)
for d in ("scripts", "req"):
    (TRABAJO / d).mkdir(exist_ok=True)
REPO_SHA = "57b9d459f5adfb5c83889282bb7aee2d392d62c6"   # github.com/D4m0p/DeepHolmes, 2026-12-10

gpus = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                      capture_output=True, text=True).stdout.strip().splitlines()
print("GPU:", gpus or "NINGUNA")
assert gpus, "Active la GPU: Settings → Accelerator → GPU T4 x2"
N_GPUS = len(gpus)
libre = shutil.disk_usage(TRABAJO).free / 1e9
print(f"Disco libre en {TRABAJO}: {libre:.0f} GB")
assert libre > 25, "Hacen falta al menos 25 GB libres de disco"
assert subprocess.run(["curl", "-sfI", "https://huggingface.co"], capture_output=True).returncode == 0, \
    "Sin internet: Settings → Internet → On (requiere cuenta verificada con teléfono)"

try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN: cargado desde los secretos de Kaggle")
except Exception:
    print("HF_TOKEN: no encontrado (Add-ons → Secrets → HF_TOKEN)")
NECESITA_TOKEN = globals().get("NECESITA_TOKEN", False)   # el notebook de video lo pone en True antes
if NECESITA_TOKEN:
    assert os.environ.get("HF_TOKEN"), "Este notebook necesita el secreto HF_TOKEN"

# @@ entornos
# %%
# Código de DeepHolmes (repositorio público, versión fija) y entornos aislados con uv.
# uv guarda cada paquete una sola vez en su caché y lo enlaza en los entornos.
def sh(cmd, **kw):
    print("$", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)

sh([sys.executable, "-m", "pip", "install", "-q", "uv==0.13.14"])
REPO = TRABAJO / "DeepHolmes"
if not REPO.exists():
    sh(["git", "clone", "-q", "https://github.com/D4m0p/DeepHolmes", str(REPO)])
sh(["git", "-C", str(REPO), "checkout", "-q", REPO_SHA])
os.environ["UV_CACHE_DIR"] = str(TRABAJO / "uv-cache")
os.environ["UV_LINK_MODE"] = "hardlink"
os.environ["COQUI_TOS_AGREED"] = "1"
os.environ["DFLAB_MODELOS_DIR"] = str(TRABAJO / "modelos")
os.environ["PYTHONPATH"] = f"{REPO / 'src'}:{REPO / 'scripts'}:{TRABAJO / 'scripts'}"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["MPLBACKEND"] = "Agg"   # el del kernel de Kaggle no existe en los entornos aislados (F5-TTS fallaba)

def crear_entornos(pedidos):
    """pedidos: {nombre: versión de Python}. Se instalan en paralelo; devuelve {nombre: python}."""
    procs = {}
    for nombre, py in pedidos.items():
        env = TRABAJO / "envs" / nombre
        if (env / "listo").exists():
            continue
        cmd = (f"uv venv -q --python {py} {env} && "
               f"uv pip install -q --python {env}/bin/python -r {TRABAJO}/req/{nombre}.txt "
               f"--extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match && "
               f"touch {env}/listo")
        procs[nombre] = subprocess.Popen(cmd, shell=True, stdout=open(TRABAJO / f"env_{nombre}.log", "w"),
                                         stderr=subprocess.STDOUT)
    t0 = time.time()
    for nombre, p in procs.items():
        if p.wait() != 0:
            print(open(TRABAJO / f"env_{nombre}.log").read()[-3000:])
            raise RuntimeError(f"falló el entorno {nombre}")
        print(f"entorno {nombre} listo ({time.time() - t0:.0f} s)", flush=True)
    py = {n: str(TRABAJO / "envs" / n / "bin" / "python") for n in pedidos}
    for n, p in py.items():
        sh([p, "-c", "import torch; assert torch.cuda.is_available(); "
                     f"print('{n}: torch', torch.__version__, torch.cuda.get_device_name(0))"])
    return py

def pesos_deepholmes(py):
    """Pesos de los detectores desde los repositorios de sus autores, revisión fija (dflab.modelos_origen)."""
    sh([py, "-m", "dflab.modelos_origen", os.environ["DFLAB_MODELOS_DIR"]])

def ffmpeg_completo(py):
    """Pone primero en el PATH el ffmpeg estático: el de Kaggle no trae libopencore_amrnb (canal AMR)
    y dflab usa el primer `ffmpeg` que encuentra. Falla ya si falta algún códec."""
    ruta = subprocess.run([py, "-c", "import static_ffmpeg.run as r; "
                           "print(r.get_or_fetch_platform_executables_else_raise()[0])"],
                          check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
    os.environ["PATH"] = f"{Path(ruta).parent}:{os.environ['PATH']}"
    codecs = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    faltan = [c for c in ("libopencore_amrnb", "libopus", "libx264") if c not in codecs]
    if faltan:
        raise RuntimeError(f"a ffmpeg le faltan códecs: {faltan} ({shutil.which('ffmpeg')})")
    print("ffmpeg:", shutil.which("ffmpeg"), "(amr, opus y x264 disponibles)", flush=True)

# @@ gpu
# %%writefile /tmp/dh/scripts/en_gpu.py
"""Pasa a la GPU los modelos de DeepHolmes sin tocar su código: envuelve la red para que reciba
el lote en la GPU y devuelva el resultado en la CPU, que es lo que esperan `.score` y `.logits`."""
import numpy as np
import torch


class EnGPU(torch.nn.Module):
    def __init__(self, red, dispositivo):
        super().__init__()
        self.red, self.dispositivo = red.to(dispositivo).eval(), dispositivo

    def forward(self, x):
        return self.red(x.to(self.dispositivo)).float().cpu()


def comparar(nombre, cpu, gpu, tolerancia=1e-2):
    """Comprobación de que la GPU da los mismos puntajes que la CPU (precisión float32)."""
    d = float(np.max(np.abs(np.asarray(cpu) - np.asarray(gpu))))
    print(f"{nombre}: diferencia máxima CPU-GPU {d:.2e}", flush=True)
    assert d < tolerancia, f"{nombre}: la GPU no reproduce los puntajes de CPU ({d})"
    return d
