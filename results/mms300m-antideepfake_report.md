# mms300m-antideepfake: hispaspoof (test), mitad de evaluación, n=142 archivos
Umbral τ fijado en EER de audio limpio (mitad cal) = -2.324

| canal                    |   EER % | IC95 %    |   AUROC |   ECE |   FPR@τ_limpio % |   FNR@τ_limpio % |
|:-------------------------|--------:|:----------|--------:|------:|-----------------:|-----------------:|
| clean                    |    0.71 | 0.0-4.2   |    1.00 |  0.04 |             0.00 |             4.17 |
| opus_voice:bitrate=12000 |    9.17 | 2.8-14.1  |    0.97 |  0.09 |            48.57 |             1.39 |
| amr_nb+loss=5            |    4.19 | 1.4-13.4  |    0.98 |  0.06 |             4.29 |             6.94 |
| noise:snr=5,kind=pink    |   23.21 | 17.6-32.5 |    0.81 |  0.26 |             1.43 |            43.06 |

## AUROC por generador (limpio) frente a voz real

| generador   |   n |   AUROC |
|:------------|----:|--------:|
| elevenlabs  |   9 |    1.00 |
| f5-tts      |  15 |    1.00 |
| fish-speech |  15 |    1.00 |
| xtts-v1     |  13 |    1.00 |
| xtts-v2     |  13 |    1.00 |
| your-tts    |   7 |    1.00 |
