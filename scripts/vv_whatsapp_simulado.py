"""Canal de nota de voz de WhatsApp SIMULADO en local, pasando por el analizador completo de la app.

No se usa la aplicación de WhatsApp: cada audio se codifica con ffmpeg a Ogg/Opus mono 48 kHz,
modo voip, ~18,5 kbps (lo medido en 7 notas de voz reales, 18,4-19,9 kbps), y el .ogg resultante
entra por dflab.app.analizador.Analizador.analizar, igual que una subida a la web
(inspección del contenedor, decodificación hasta 30 s, media de Platt por ventanas, corte 0,5).

Audios: los normalizados de data/voz_largos/audio (reales FLEURS/MLS y falsos ya conocidos)
y de data/voz_clonacion_moderna/audio (F5-TTS, XTTS-v2).
    python scripts/vv_whatsapp_simulado.py correr [N]   # reanudable; N = tope de archivos
    python scripts/vv_whatsapp_simulado.py informe
"""
import csv
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
SALIDA = R / "results" / "vv_whatsapp_simulado.csv"
INFORME = R / "results" / "vv_whatsapp_simulado_informe.md"
BITRATE = "18500"
FUENTES = [R / "data" / "voz_largos" / "audio", R / "data" / "voz_clonacion_moderna" / "audio"]
CAMPOS = ["filename", "grupo", "label", "veredicto", "p", "segundos"]


def grupo(nombre: str) -> str:
    n = nombre.removesuffix(".wav")
    for g in ("real_fleurs", "real_mls", "fake_kokoro", "fake_mms", "fake_clon", "fake_vc"):
        if n.startswith(g):
            return g
    m = re.match(r"fake_(f5|xtts)_", n)
    if m:
        return "fake_" + m.group(1)
    raise ValueError(nombre)


def a_whatsapp(wav: Path, ogg: Path) -> None:
    from dflab.channels import _ffmpeg_path
    subprocess.run([_ffmpeg_path(), "-v", "error", "-y", "-i", str(wav), "-ac", "1", "-ar", "48000",
                    "-c:a", "libopus", "-application", "voip", "-vbr", "on", "-b:a", BITRATE, str(ogg)],
                   check=True, timeout=120)


def correr(tope: int | None = None) -> None:
    from dflab.app.analizador import Analizador

    class Captura(Analizador):
        def _probabilidades(self, pista, cfg, entrada):
            self.ultimo = super()._probabilidades(pista, cfg, entrada)
            return self.ultimo

    an = Captura(json.loads((R / "config" / "umbrales.json").read_text()))
    hechos = set()
    if SALIDA.exists():
        hechos = {r["filename"] for r in csv.DictReader(SALIDA.open())}
    archivos = [f for d in FUENTES for f in sorted(d.glob("*.wav")) if f.name not in hechos]
    if tope:
        archivos = archivos[:tope]
    nuevo = not SALIDA.exists()
    with SALIDA.open("a", newline="") as fh, tempfile.TemporaryDirectory() as tmp:
        w = csv.DictWriter(fh, CAMPOS)
        if nuevo:
            w.writeheader()
        for i, f in enumerate(archivos, 1):
            ogg = Path(tmp) / "nota.ogg"
            a_whatsapp(f, ogg)
            an.ultimo = None
            r = an.analizar(ogg)
            g = grupo(f.name)
            p = an.ultimo[0] if an.ultimo else ""
            w.writerow(dict(filename=f.name, grupo=g, label=int(g.startswith("fake")),
                            veredicto=r.veredicto, p=p, segundos=r.segundos))
            fh.flush()
            if i % 25 == 0:
                print(i, "de", len(archivos), flush=True)
    print("listo", flush=True)


def informe() -> None:
    import pandas as pd
    d = pd.read_csv(SALIDA)
    filas = ["# Canal de WhatsApp simulado (Opus mono 48 kHz, voip, ~18,5 kbps) por el analizador de la app",
             "",
             "Cada audio normalizado se codificó en local a Ogg/Opus como una nota de voz de WhatsApp "
             "(parámetros medidos en 7 notas reales) y el .ogg pasó por `Analizador.analizar`, igual que "
             "una subida a la web. No se usó la aplicación de WhatsApp. Regla de la app sin reajuste.",
             "",
             "| Grupo | Audios | «generado» | «real» | «duda» | p media | p mín | p máx |",
             "|---|---|---|---|---|---|---|---|"]
    for g, x in d.groupby("grupo", sort=False):
        v = x.veredicto.value_counts()
        filas.append(f"| {g} | {len(x)} | {v.get('generado', 0)} | {v.get('real', 0)} | {v.get('duda', 0)} "
                     f"| {x.p.mean():.3f} | {x.p.min():.3f} | {x.p.max():.3f} |")
    re_ = d[d.label == 0]
    fa = d[d.label == 1]
    filas += ["",
              f"Reales marcados «generado» (falsos positivos): {(re_.veredicto == 'generado').sum()} de {len(re_)}. "
              f"Sintéticos que pasan por «real»: {(fa.veredicto == 'real').sum()} de {len(fa)}. "
              f"«duda»: {(d.veredicto == 'duda').sum()}. Tiempo medio por archivo: {d.segundos.mean():.1f} s.",
              "",
              "Límites: canal simulado, no el de la aplicación real (que además puede aplicar su propio "
              "procesamiento de micrófono); los falsos son de generadores ya vistos o de su familia; "
              "las 7 notas reales de WhatsApp se midieron aparte (7/7 «real»)."]
    INFORME.write_text("\n".join(filas) + "\n")
    print("\n".join(filas))


if __name__ == "__main__":
    if sys.argv[1] == "correr":
        correr(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        informe()
