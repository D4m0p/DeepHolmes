# w2v2-aasist: HISPASpoof (test), mitad de evaluación, n=142 archivos
Umbral τ fijado en EER de audio limpio (mitad cal) = 2.315

| canal                    |   EER % | IC95 %    |   AUROC |   ECE |   FPR@τ_limpio % |   FNR@τ_limpio % |
|:-------------------------|--------:|:----------|--------:|------:|-----------------:|-----------------:|
| clean                    |   28.15 | 22.5-38.0 |    0.80 |  0.31 |            24.29 |            30.56 |
| g711_ulaw                |   30.99 | 21.1-37.4 |    0.81 |  0.29 |            34.29 |            26.39 |
| amr_nb                   |   26.75 | 21.1-36.0 |    0.80 |  0.30 |            42.86 |            19.44 |
| opus_voice               |   30.28 | 22.5-38.0 |    0.80 |  0.32 |            25.71 |            30.56 |
| opus_voice:bitrate=12000 |   30.30 | 21.8-36.6 |    0.77 |  0.31 |            45.71 |            20.83 |
| mp3_64k                  |   27.44 | 21.8-36.7 |    0.80 |  0.30 |            25.71 |            30.56 |
| resample_8k              |   26.75 | 21.1-35.9 |    0.80 |  0.30 |            34.29 |            27.78 |
| amr_nb+loss=5            |   34.50 | 26.1-42.3 |    0.74 |  0.31 |            48.57 |            13.89 |
| noise:snr=15,kind=pink   |   33.81 | 27.3-43.7 |    0.73 |  0.29 |            40.00 |            29.17 |
| noise:snr=5,kind=pink    |   38.02 | 31.7-47.9 |    0.64 |  0.30 |            35.71 |            40.28 |

## AUROC por generador (limpio) frente a voz real

| generador   |   n |   AUROC |
|:------------|----:|--------:|
| elevenlabs  |   9 |    0.82 |
| f5-tts      |  15 |    0.61 |
| fish-speech |  15 |    0.93 |
| xtts-v1     |  13 |    0.65 |
| xtts-v2     |  13 |    0.96 |
| your-tts    |   7 |    0.87 |
