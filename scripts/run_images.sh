#!/usr/bin/env bash
# Corre los dos detectores de imagen sobre los dos conjuntos (reanudable por canal).
set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
export PYTHONWARNINGS=ignore
for ds in modern commfor; do
  for m in commfor384 commfor_frontier; do
    echo "== $m $ds $(date +%T)"
    python -m dflab.eval_image run --model "$m" --dataset "$ds"
  done
done
echo FIN
