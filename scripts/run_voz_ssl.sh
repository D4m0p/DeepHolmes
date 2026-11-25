#!/usr/bin/env bash
# Corridas de detectores de voz SSL (<=4 hilos), con las mismas muestras que W2V2-AASIST
# (HISPASpoof 150+150, VoxENES 150+300). Uso: scripts/run_voz_ssl.sh MODELO [canales...]
# Reanudable por canal; sin canales, solo 'clean'.
cd "$(dirname "$0")/.." && . .venv/bin/activate
M=$1; shift
CH=("$@"); [ ${#CH[@]} -eq 0 ] && CH=(clean)
python -m dflab.detectors_ssl run --model "$M" --dataset voxenes --threads 4 --n-real 150 --n-fake 300 --channels "${CH[@]}"
python -m dflab.detectors_ssl run --model "$M" --dataset hispaspoof --threads 4 --n-real 150 --n-fake 150 --channels "${CH[@]}"
