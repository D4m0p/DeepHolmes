"""Arma los notebooks de Kaggle a partir de kaggle/fuentes/*.py (formato «percent»).

    python kaggle/construir.py            # escribe kaggle/0N_*.ipynb
    python kaggle/construir.py --scripts DIR   # además, extrae los %%writefile a DIR (pruebas locales)

Convenciones de las fuentes:
  # %% [markdown]        celda de texto (cada línea empieza con «# »)
  # %%                    celda de código
  # %%writefile RUTA      celda que escribe un script (en el notebook queda como «%%writefile RUTA»)
  # @COMUN nombre         inserta la celda «nombre» de fuentes/comun.py
  # @REQ nombre           inserta una celda que escribe /tmp/dh/req/nombre.txt desde requisitos/
"""
import json
import re
import sys
from pathlib import Path

K = Path(__file__).resolve().parent


def celdas(texto):
    """Divide una fuente en celdas: lista de (tipo, líneas)."""
    out, tipo, buf = [], None, []

    def cerrar():
        if tipo and any(l.strip() for l in buf):
            while buf and not buf[-1].strip():
                buf.pop()
            out.append((tipo, list(buf)))

    for linea in texto.splitlines():
        m = re.match(r"# %%(.*)$", linea)
        if m:
            cerrar()
            resto = m.group(1).strip()
            if resto == "[markdown]":
                tipo, buf = "markdown", []
            elif resto.startswith("writefile"):
                tipo, buf = "code", ["%%" + resto]
            else:
                tipo, buf = "code", []
            continue
        if re.match(r"# @(COMUN|REQ) ", linea):
            cerrar()
            out.append(("directiva", [linea]))
            tipo, buf = "code", []
            continue
        buf.append(linea)
    cerrar()
    return out


def comunes():
    partes = re.split(r"^# @@ (\w+)\n", (K / "fuentes" / "comun.py").read_text(), flags=re.M)
    return {partes[i]: celdas(partes[i + 1]) for i in range(1, len(partes), 2)}


def expandir(lista, com):
    out = []
    for tipo, lineas in lista:
        if tipo != "directiva":
            out.append((tipo, lineas))
            continue
        clase, nombre = lineas[0].split()[1:3]
        if clase == "@COMUN":
            out += com[nombre]
        else:
            req = (K / "requisitos" / f"{nombre}.txt").read_text().splitlines()
            out.append(("code", [f"%%writefile /tmp/dh/req/{nombre}.txt", *req]))
    return out


def a_ipynb(lista):
    nb_celdas = []
    for tipo, lineas in lista:
        if tipo == "markdown":
            lineas = [re.sub(r"^# ?", "", l) for l in lineas]
        fuente = [l + "\n" for l in lineas]
        fuente[-1] = fuente[-1].rstrip("\n")
        c = {"cell_type": tipo, "metadata": {}, "source": fuente}
        if tipo == "code":
            c.update(execution_count=None, outputs=[])
        nb_celdas.append(c)
    return {"cells": nb_celdas, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"},
                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                                    "isGpuEnabled": True, "dataSources": []}}}


def main():
    com = comunes()
    destino_scripts = Path(sys.argv[sys.argv.index("--scripts") + 1]) if "--scripts" in sys.argv else None
    for f in sorted((K / "fuentes").glob("0*.py")):
        lista = expandir(celdas(f.read_text()), com)
        (K / f"{f.stem}.ipynb").write_text(json.dumps(a_ipynb(lista), ensure_ascii=False, indent=1) + "\n")
        print(f"{f.stem}.ipynb: {len(lista)} celdas")
        if destino_scripts:
            for tipo, lineas in lista:
                if tipo == "code" and lineas[0].startswith("%%writefile /tmp/dh/scripts/"):
                    p = destino_scripts / Path(lineas[0].split()[1]).name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text("\n".join(lineas[1:]) + "\n")


if __name__ == "__main__":
    main()
