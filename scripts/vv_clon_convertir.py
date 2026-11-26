"""Clonación de timbre con OpenVoice v2 (MIT): voz base Kokoro -> voz de una referencia real.

Se ejecuta con el entorno aparte (external/openvoice-env/ov, Python 3.10):
    external/openvoice-env/ov/bin/python scripts/vv_clon_convertir.py
Para cada referencia toma 3 enunciados de Kokoro (voces distintas) y les cambia el
timbre al de la referencia. Salida: data/voz_clonacion/out/clon_<hablante>_<k>.wav
"""
import sys
from pathlib import Path

import torch

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "external/openvoice-env/src"))
from openvoice.api import ToneColorConverter  # noqa: E402

torch.set_num_threads(4)
CK = R / "external/openvoice-env/ckpt/converter"
C = R / "data/voz_clonacion"
tcc = ToneColorConverter(str(CK / "config.json"), device="cpu")
tcc.load_ckpt(str(CK / "checkpoint.pth"))
tcc.add_watermark = lambda audio, message: audio   # sin marca de agua de OpenVoice (un atacante la quitaría; evita un atajo)

refs = sorted((C / "refs").glob("ref_*.wav"))
bases = sorted((R / "data/voz_verificacion/raw/fakes_raw").glob("kokoro_*.wav"))
(C / "out").mkdir(exist_ok=True)
for i, ref in enumerate(refs):
    h = ref.stem.removeprefix("ref_")
    tgt = tcc.extract_se([str(ref)])
    for k in range(3):
        base = bases[(i * 3 + k) * 2 % len(bases)]          # 3 enunciados distintos por hablante
        src = tcc.extract_se([str(base)])
        out = C / "out" / f"clon_{h}_{k}.wav"
        if out.exists():
            continue
        tcc.convert(audio_src_path=str(base), src_se=src, tgt_se=tgt, output_path=str(out), tau=0.3, message="")
        print(out.name, base.name, flush=True)


# Conversión de voz humana real -> timbre de otra persona (el fraude típico):
# la fuente es habla real de un hablante ajeno al conjunto; sin huellas de TTS en la base.
fuentes = sorted((C / "fuentes").glob("src_*.wav"))
for j, srcf in enumerate(fuentes):
    s_id = srcf.stem.removeprefix("src_")
    src = tcc.extract_se([str(srcf)])
    for off in range(3):
        ref = refs[(j + 1 + off) % len(refs)]   # otro hablante: nunca el mismo
        h = ref.stem.removeprefix("ref_")
        out = C / "out" / f"vc_{h}_{s_id}.wav"
        if out.exists():
            continue
        tgt = tcc.extract_se([str(ref)])
        tcc.convert(audio_src_path=str(srcf), src_se=src, tgt_se=tgt, output_path=str(out), tau=0.3, message="")
        print(out.name, flush=True)
