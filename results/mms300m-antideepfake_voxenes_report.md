# mms300m-antideepfake: voxenes (test), mitad de evaluación, n=227 archivos
Umbral τ fijado en EER de audio limpio (mitad cal) = -4.157

| canal                    |   EER % | IC95 %    |   AUROC |   ECE |   FPR@τ_limpio % |   FNR@τ_limpio % |
|:-------------------------|--------:|:----------|--------:|------:|-----------------:|-----------------:|
| clean                    |    1.98 | 0.0-3.1   |    1.00 |  0.10 |             0.00 |             3.31 |
| opus_voice:bitrate=12000 |    9.24 | 5.2-13.3  |    0.96 |  0.10 |            81.58 |             0.00 |
| amr_nb+loss=5            |    8.91 | 5.7-13.7  |    0.98 |  0.06 |            35.53 |             0.00 |
| noise:snr=5,kind=pink    |   39.94 | 31.7-45.1 |    0.65 |  0.57 |            14.47 |            70.20 |

## AUROC por generador (limpio) frente a voz real

| generador     |   n |   AUROC |
|:--------------|----:|--------:|
| chatterbox_ml |  50 |    1.00 |
| cosyvoice3    |  54 |    1.00 |
| qwen3_tts     |  47 |    1.00 |
