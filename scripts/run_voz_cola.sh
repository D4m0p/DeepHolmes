#!/usr/bin/env bash
# Cola secuencial (<=4 hilos): canales restantes de tropa y luego mms300m.
cd "$(dirname "$0")/.."
while pgrep -f "dflab.detectors_ssl run" >/dev/null; do sleep 20; done
ALL=(clean g711_ulaw amr_nb opus_voice opus_voice:bitrate=12000 mp3_64k resample_8k amr_nb+loss=5 noise:snr=15,kind=pink noise:snr=5,kind=pink)
scripts/run_voz_ssl.sh tropa-voice-mini "${ALL[@]}"
scripts/run_voz_ssl.sh mms300m-antideepfake "${ALL[@]}"
