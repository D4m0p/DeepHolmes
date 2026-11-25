#!/usr/bin/env bash
# Cola secuencial (<=4 hilos) de la verificación independiente.
cd "$(dirname "$0")/.." && . .venv/bin/activate
export PYTHONPATH=src
python scripts/vv_evaluar.py tropa-voice-mini
FOUR=(clean opus_voice:bitrate=12000 "amr_nb+loss=5" "noise:snr=5,kind=pink")
python scripts/vv_evaluar.py mms300m-antideepfake "${FOUR[@]}"
python scripts/vv_evaluar.py w2v2-aasist "${FOUR[@]}"
python scripts/vv_evaluar.py aasist
