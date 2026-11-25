# tropa-voice-mini: hispaspoof (test), mitad de evaluación, n=142 archivos
Umbral τ fijado en EER de audio limpio (mitad cal) = 3.061

| canal                    |   EER % | IC95 %   |   AUROC |   ECE |   FPR@τ_limpio % |   FNR@τ_limpio % |
|:-------------------------|--------:|:---------|--------:|------:|-----------------:|-----------------:|
| clean                    |    0.00 | 0.0-0.0  |    1.00 |  0.01 |             0.00 |             5.56 |
| g711_ulaw                |    0.00 | 0.0-0.0  |    1.00 |  0.02 |             0.00 |             4.17 |
| amr_nb                   |    0.00 | 0.0-0.0  |    1.00 |  0.04 |             0.00 |             4.17 |
| opus_voice               |    0.00 | 0.0-0.0  |    1.00 |  0.02 |             0.00 |             5.56 |
| opus_voice:bitrate=12000 |    0.00 | 0.0-0.0  |    1.00 |  0.02 |             0.00 |            11.11 |
| mp3_64k                  |    0.00 | 0.0-0.0  |    1.00 |  0.02 |             0.00 |             5.56 |
| resample_8k              |    0.00 | 0.0-0.0  |    1.00 |  0.02 |             0.00 |             4.17 |
| amr_nb+loss=5            |    0.00 | 0.0-0.0  |    1.00 |  0.04 |             0.00 |             4.17 |
| noise:snr=15,kind=pink   |    0.00 | 0.0-0.0  |    1.00 |  0.02 |             0.00 |             6.94 |
| noise:snr=5,kind=pink    |    1.41 | 0.0-4.9  |    1.00 |  0.04 |             0.00 |            31.94 |

## AUROC por generador (limpio) frente a voz real

| generador   |   n |   AUROC |
|:------------|----:|--------:|
| elevenlabs  |   9 |    1.00 |
| f5-tts      |  15 |    1.00 |
| fish-speech |  15 |    1.00 |
| xtts-v1     |  13 |    1.00 |
| xtts-v2     |  13 |    1.00 |
| your-tts    |   7 |    1.00 |
