# aasist: voxenes (test), mitad de evaluación, n=450 archivos
Umbral τ fijado en EER de audio limpio (mitad cal) = 2.736

| canal                    |   EER % | IC95 %    |   AUROC |   ECE |   FPR@τ_limpio % |   FNR@τ_limpio % |
|:-------------------------|--------:|:----------|--------:|------:|-----------------:|-----------------:|
| clean                    |   41.50 | 36.8-48.6 |    0.60 |  0.25 |            42.67 |            41.00 |
| g711_ulaw                |   41.33 | 33.9-45.8 |    0.64 |  0.30 |            62.00 |            12.00 |
| amr_nb                   |   44.83 | 39.3-49.2 |    0.61 |  0.32 |            77.33 |             3.67 |
| opus_voice               |   41.33 | 36.0-47.8 |    0.62 |  0.25 |            44.67 |            32.00 |
| opus_voice:bitrate=12000 |   39.33 | 34.6-45.3 |    0.64 |  0.27 |            52.00 |            20.00 |
| mp3_64k                  |   39.33 | 35.4-46.9 |    0.61 |  0.24 |            40.00 |            40.00 |
| resample_8k              |   41.83 | 33.5-46.1 |    0.64 |  0.29 |            60.00 |            12.67 |
| amr_nb+loss=5            |   38.67 | 33.4-42.8 |    0.67 |  0.32 |            80.00 |             1.00 |
| noise:snr=15,kind=pink   |   53.17 | 47.4-58.7 |    0.50 |  0.26 |            35.33 |            75.67 |
| noise:snr=5,kind=pink    |   53.83 | 47.6-58.4 |    0.46 |  0.30 |            30.00 |            84.67 |

## AUROC por generador (limpio) frente a voz real

| generador     |   n |   AUROC |
|:--------------|----:|--------:|
| chatterbox_ml | 100 |    0.51 |
| cosyvoice3    | 100 |    0.75 |
| qwen3_tts     | 100 |    0.55 |
