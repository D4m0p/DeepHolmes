# aasist: HISPASpoof (test), mitad de evaluación, n=393 archivos
Umbral τ fijado en EER de audio limpio (mitad cal) = 0.580

| canal                    |   EER % | IC95 %    |   AUROC |   ECE |   FPR@τ_limpio % |   FNR@τ_limpio % |
|:-------------------------|--------:|:----------|--------:|------:|-----------------:|-----------------:|
| clean                    |   38.17 | 34.4-42.5 |    0.69 |  0.32 |            29.15 |            41.75 |
| g711_ulaw                |   37.65 | 32.3-41.7 |    0.71 |  0.34 |            51.26 |            29.90 |
| amr_nb                   |   35.62 | 30.8-40.5 |    0.71 |  0.37 |            75.88 |             8.76 |
| opus_voice               |   37.65 | 32.3-41.5 |    0.71 |  0.30 |            33.17 |            37.11 |
| opus_voice:bitrate=12000 |   33.59 | 29.2-37.7 |    0.74 |  0.31 |            48.24 |            27.32 |
| mp3_64k                  |   39.68 | 33.8-42.5 |    0.69 |  0.31 |            29.65 |            42.78 |
| resample_8k              |   35.63 | 31.6-40.7 |    0.71 |  0.34 |            48.74 |            30.41 |
| amr_nb+loss=5            |   31.04 | 26.5-35.6 |    0.77 |  0.42 |            82.41 |             7.73 |
| noise:snr=15,kind=pink   |   30.27 | 24.9-33.6 |    0.78 |  0.23 |            40.20 |            20.10 |
| noise:snr=5,kind=pink    |   38.43 | 34.6-44.0 |    0.64 |  0.46 |            90.45 |             3.09 |

## AUROC por generador (limpio) frente a voz real

| generador   |   n |   AUROC |
|:------------|----:|--------:|
| elevenlabs  |  29 |    0.80 |
| f5-tts      |  32 |    0.42 |
| fish-speech |  30 |    0.84 |
| xtts-v1     |  36 |    0.65 |
| xtts-v2     |  37 |    0.91 |
| your-tts    |  30 |    0.52 |
