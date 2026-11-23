# w2v2-aasist: voxenes (test), mitad de evaluación, n=227 archivos
Umbral τ fijado en EER de audio limpio (mitad cal) = 3.388

| canal                    |   EER % | IC95 %    |   AUROC |   ECE |   FPR@τ_limpio % |   FNR@τ_limpio % |
|:-------------------------|--------:|:----------|--------:|------:|-----------------:|-----------------:|
| clean                    |   45.22 | 37.1-53.3 |    0.54 |  0.32 |            46.05 |            39.74 |
| g711_ulaw                |   42.90 | 35.2-49.8 |    0.60 |  0.31 |            48.68 |            25.17 |
| amr_nb                   |   43.23 | 35.4-52.1 |    0.60 |  0.32 |            71.05 |             9.93 |
| opus_voice               |   43.89 | 37.4-53.3 |    0.56 |  0.31 |            52.63 |            30.46 |
| opus_voice:bitrate=12000 |   60.40 | 52.5-65.7 |    0.43 |  0.34 |            86.84 |             8.61 |
| mp3_64k                  |   44.55 | 35.6-52.9 |    0.56 |  0.32 |            48.68 |            33.77 |
| resample_8k              |   42.91 | 35.4-49.0 |    0.60 |  0.31 |            47.37 |            27.15 |
| amr_nb+loss=5            |   37.30 | 29.1-44.5 |    0.66 |  0.33 |            84.21 |             9.27 |
| noise:snr=15,kind=pink   |   50.17 | 38.9-56.8 |    0.49 |  0.33 |            61.84 |            21.19 |
| noise:snr=5,kind=pink    |   47.19 | 41.4-58.8 |    0.47 |  0.33 |            61.84 |            29.14 |

## AUROC por generador (limpio) frente a voz real

| generador     |   n |   AUROC |
|:--------------|----:|--------:|
| chatterbox_ml |  50 |    0.51 |
| cosyvoice3    |  54 |    0.61 |
| qwen3_tts     |  47 |    0.48 |
