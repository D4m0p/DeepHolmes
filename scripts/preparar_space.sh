#!/usr/bin/env bash
# Arma un contexto de construcción limpio para el Space de DeepHolmes.
# Uso: scripts/preparar_space.sh [--local] [DESTINO]
#   --local   copia los pesos de imagen y voz desde models/ (construcción local);
#             sin esto, el Dockerfile los descarga de los repositorios de sus autores.
# Sin DESTINO crea un directorio temporal y lo imprime. No publica nada.
set -euo pipefail

raiz="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
local_modelos=0
destino=""
for a in "$@"; do
  case "$a" in
    --local) local_modelos=1 ;;
    *) destino="$a" ;;
  esac
done
[ -n "$destino" ] || destino="$(mktemp -d -t deepholmes-space.XXXXXX)"
mkdir -p "$destino"
if [ -n "$(ls -A "$destino")" ]; then
  echo "El destino $destino no está vacío" >&2
  exit 1
fi

# Solo código, interfaz y configuración: nada de data/, external/, results/
cp -r "$raiz/src" "$destino/src"
mkdir -p "$destino/web"
cp -r "$raiz/web/app" "$destino/web/app"
cp -r "$raiz/config" "$destino/config"
cp "$raiz/pyproject.toml" "$raiz/Dockerfile" "$raiz/LICENSE" "$raiz/NOTICE" "$destino/"
cp "$raiz/README_SPACE.md" "$destino/README.md"
find "$destino" -name __pycache__ -type d -prune -exec rm -rf {} +
rm -rf "$destino"/src/*.egg-info

mkdir -p "$destino/modelos"
if [ "$local_modelos" = 1 ]; then
  for m in commfor-384 commfor-frontier-2026-08; do
    mkdir -p "$destino/modelos/$m"
    for f in config.json model.safetensors calibrator.json; do
      [ -f "$raiz/models/$m/$f" ] && cp "$raiz/models/$m/$f" "$destino/modelos/$m/$f"
    done
  done
  mkdir -p "$destino/modelos/tropa-voice-mini"
  for f in config.json serving_head.json model.safetensors; do
    cp "$raiz/models/tropa-voice-mini/$f" "$destino/modelos/tropa-voice-mini/$f"
  done
else
  touch "$destino/modelos/.vacio"
fi

echo "$destino"
