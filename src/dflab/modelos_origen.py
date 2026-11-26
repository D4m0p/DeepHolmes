"""Descarga los pesos desde los repositorios de sus autores, fijados a una revisión exacta.

    python -m dflab.modelos_origen DESTINO

Se verificó que estos archivos son idénticos byte a byte a los usados en las
evaluaciones (2026-11-26). Si un archivo ya existe en DESTINO (copia local), no se descarga.
"""
import sys
from pathlib import Path

ORIGENES = {
    "commfor-384": ("OwensLab/commfor-model-384",                       # MIT
                    "6076002bf0d9dd37537f965ee2f06f826c333b61",
                    ["config.json", "model.safetensors"]),
    "commfor-frontier-2026-08": ("Thermostatic/community-forensics-frontier-detector-2026-08",  # MIT
                                 "16db135220b318d811b207db576d90368980b595",
                                 ["config.json", "model.safetensors", "calibrator.json"]),
    "tropa-voice-mini": ("wasitaigeneratedcom/ai-voice-detector-small",  # Apache-2.0
                         "4858b4064b1f8530def904e6340d2780ad847160",
                         ["config.json", "serving_head.json", "model.safetensors"]),
}


def descargar(destino: Path) -> None:
    from huggingface_hub import hf_hub_download
    for carpeta, (repo, rev, archivos) in ORIGENES.items():
        for f in archivos:
            if (destino / carpeta / f).exists():
                continue
            hf_hub_download(repo, f, revision=rev, local_dir=destino / carpeta)
            print(f"{carpeta}/{f} <- {repo}@{rev[:12]}", flush=True)


if __name__ == "__main__":
    descargar(Path(sys.argv[1]))
