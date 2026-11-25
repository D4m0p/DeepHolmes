# tropa-voice-mini: voxenes (test), mitad de evaluación, n=227 archivos
Umbral τ fijado en EER de audio limpio (mitad cal) = -2.300

| canal                    |   EER % | IC95 %   |   AUROC |   ECE |   FPR@τ_limpio % |   FNR@τ_limpio % |
|:-------------------------|--------:|:---------|--------:|------:|-----------------:|-----------------:|
| clean                    |    0.33 | 0.0-2.5  |    1.00 |  0.04 |             0.00 |             1.32 |
| g711_ulaw                |    0.00 | 0.0-0.0  |    1.00 |  0.02 |             0.00 |             0.00 |
| amr_nb                   |    0.99 | 0.0-1.6  |    1.00 |  0.03 |            10.53 |             0.00 |
| opus_voice               |    0.00 | 0.0-0.0  |    1.00 |  0.02 |             1.32 |             0.00 |
| opus_voice:bitrate=12000 |    2.97 | 0.0-4.8  |    1.00 |  0.03 |             6.58 |             0.00 |
| mp3_64k                  |    0.00 | 0.0-0.0  |    1.00 |  0.02 |             0.00 |             0.00 |
| resample_8k              |    0.00 | 0.0-0.0  |    1.00 |  0.02 |             0.00 |             0.00 |
| amr_nb+loss=5            |    1.32 | 0.0-2.8  |    1.00 |  0.02 |             6.58 |             0.00 |
| noise:snr=15,kind=pink   |    3.96 | 1.3-7.5  |    0.99 |  0.06 |             2.63 |             4.64 |
| noise:snr=5,kind=pink    |    9.57 | 4.6-12.3 |    0.98 |  0.05 |            13.16 |             5.30 |

## AUROC por generador (limpio) frente a voz real

| generador     |   n |   AUROC |
|:--------------|----:|--------:|
| chatterbox_ml |  50 |    1.00 |
| cosyvoice3    |  54 |    1.00 |
| qwen3_tts     |  47 |    1.00 |
