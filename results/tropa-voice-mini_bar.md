# tropa-voice-mini: ¿pasa el criterio de calibración? (2026-11-23)

### tropa-voice-mini: HISPASpoof
- cal: 158 archivos; test: 142 archivos (70 reales, 72 sintéticos), 1420 filas (archivo x canal). Platt a=2.169 b=1.468.
- AUROC limpio (test, n=142): 1.000
- Umbrales buscados en cal: low=0.5 high=0.5; tras la compuerta en test: low=0.5 high=0.5 (desactivado: ninguno)

**Veredicto «Parece generado» en test, umbral oráculo (elegido en test: cota optimista).** Mejor IC95 inferior:
|   umbral |   n_pred |   acierto |   IC95_inf |   peor_canal | cumple   |
|---------:|---------:|----------:|-----------:|-------------:|:---------|
|    0.500 |      716 |     1.000 |      1.000 |        1.000 | True     |
|    0.510 |      715 |     1.000 |      1.000 |        1.000 | True     |
|    0.520 |      715 |     1.000 |      1.000 |        1.000 | True     |

**Veredicto «Parece real» en test, umbral oráculo (elegido en test: cota optimista).** Mejor IC95 inferior:
|   umbral |   n_pred |   acierto |   IC95_inf |   peor_canal | cumple   |
|---------:|---------:|----------:|-----------:|-------------:|:---------|
|    0.160 |      698 |     0.999 |      0.995 |        0.986 | True     |
|    0.150 |      698 |     0.999 |      0.995 |        0.986 | True     |
|    0.140 |      697 |     0.999 |      0.995 |        0.986 | True     |

Por canal, «generado» con umbral 0.50 (oráculo):
| canal                    |   n_pred |   acierto |
|:-------------------------|---------:|----------:|
| clean                    |       72 |     1.000 |
| g711_ulaw                |       72 |     1.000 |
| amr_nb                   |       72 |     1.000 |
| opus_voice               |       72 |     1.000 |
| opus_voice:bitrate=12000 |       72 |     1.000 |
| mp3_64k                  |       72 |     1.000 |
| resample_8k              |       72 |     1.000 |
| amr_nb+loss=5            |       72 |     1.000 |
| noise:snr=15,kind=pink   |       71 |     1.000 |
| noise:snr=5,kind=pink    |       69 |     1.000 |

Por canal, «real» con umbral 0.16 (oráculo):
| canal                    |   n_pred |   acierto |
|:-------------------------|---------:|----------:|
| clean                    |       70 |     1.000 |
| g711_ulaw                |       70 |     1.000 |
| amr_nb                   |       70 |     1.000 |
| opus_voice               |       69 |     1.000 |
| opus_voice:bitrate=12000 |       70 |     1.000 |
| mp3_64k                  |       70 |     1.000 |
| resample_8k              |       70 |     1.000 |
| amr_nb+loss=5            |       69 |     1.000 |
| noise:snr=15,kind=pink   |       70 |     1.000 |
| noise:snr=5,kind=pink    |       70 |     0.986 |

### tropa-voice-mini: VoxENES
- cal: 223 archivos; test: 227 archivos (76 reales, 151 sintéticos), 2270 filas (archivo x canal). Platt a=2.498 b=3.659.
- AUROC limpio (test, n=227): 1.000
- Umbrales buscados en cal: low=0.5 high=0.5; tras la compuerta en test: low=0.5 high=0.5 (desactivado: ninguno)

**Veredicto «Parece generado» en test, umbral oráculo (elegido en test: cota optimista).** Mejor IC95 inferior:
|   umbral |   n_pred |   acierto |   IC95_inf |   peor_canal | cumple   |
|---------:|---------:|----------:|-----------:|-------------:|:---------|
|    0.990 |     1418 |     1.000 |      1.000 |        1.000 | True     |
|    0.980 |     1429 |     0.999 |      0.995 |        0.987 | True     |
|    0.910 |     1445 |     0.997 |      0.991 |        0.987 | True     |

**Veredicto «Parece real» en test, umbral oráculo (elegido en test: cota optimista).** Mejor IC95 inferior:
|   umbral |   n_pred |   acierto |   IC95_inf |   peor_canal | cumple   |
|---------:|---------:|----------:|-----------:|-------------:|:---------|
|    0.010 |      428 |     0.999 |      0.996 |        1.000 | True     |
|    0.020 |      550 |     0.995 |      0.990 |        0.969 | True     |
|    0.050 |      688 |     0.993 |      0.987 |        0.966 | True     |

Por canal, «generado» con umbral 0.99 (oráculo):
| canal                    |   n_pred |   acierto |
|:-------------------------|---------:|----------:|
| clean                    |      137 |     1.000 |
| g711_ulaw                |      145 |     1.000 |
| amr_nb                   |      150 |     1.000 |
| opus_voice               |      146 |     1.000 |
| opus_voice:bitrate=12000 |      144 |     1.000 |
| mp3_64k                  |      146 |     1.000 |
| resample_8k              |      145 |     1.000 |
| amr_nb+loss=5            |      146 |     1.000 |
| noise:snr=15,kind=pink   |      133 |     1.000 |
| noise:snr=5,kind=pink    |      126 |     1.000 |

Por canal, «real» con umbral 0.01 (oráculo):
| canal                    |   n_pred |   acierto |
|:-------------------------|---------:|----------:|
| clean                    |       71 |     1.000 |
| g711_ulaw                |       62 |     1.000 |
| amr_nb                   |        9 |     1.000 |
| opus_voice               |       48 |     1.000 |
| opus_voice:bitrate=12000 |       28 |     1.000 |
| mp3_64k                  |       64 |     1.000 |
| resample_8k              |       56 |     1.000 |
| amr_nb+loss=5            |       18 |     1.000 |
| noise:snr=15,kind=pink   |       44 |     1.000 |
| noise:snr=5,kind=pink    |       28 |     0.982 |

### tropa-voice-mini: ambos juntos
- cal: 381 archivos; test: 369 archivos (146 reales, 223 sintéticos), 3690 filas (archivo x canal). Platt a=2.222 b=2.560.
- AUROC limpio (test, n=369): 1.000
- Umbrales buscados en cal: low=0.5 high=0.5; tras la compuerta en test: low=0.5 high=0.5 (desactivado: ninguno)

**Veredicto «Parece generado» en test, umbral oráculo (elegido en test: cota optimista).** Mejor IC95 inferior:
|   umbral |   n_pred |   acierto |   IC95_inf |   peor_canal | cumple   |
|---------:|---------:|----------:|-----------:|-------------:|:---------|
|    0.980 |     2116 |     1.000 |      1.000 |        1.000 | True     |
|    0.990 |     2106 |     1.000 |      1.000 |        1.000 | True     |
|    0.960 |     2129 |     1.000 |      1.000 |        1.000 | True     |

**Veredicto «Parece real» en test, umbral oráculo (elegido en test: cota optimista).** Mejor IC95 inferior:
|   umbral |   n_pred |   acierto |   IC95_inf |   peor_canal | cumple   |
|---------:|---------:|----------:|-----------:|-------------:|:---------|
|    0.010 |      935 |     0.999 |      0.997 |        0.992 | True     |
|    0.020 |     1146 |     0.995 |      0.990 |        0.975 | True     |
|    0.030 |     1271 |     0.994 |      0.990 |        0.972 | True     |

Por canal, «generado» con umbral 0.98 (oráculo):
| canal                    |   n_pred |   acierto |
|:-------------------------|---------:|----------:|
| clean                    |      209 |     1.000 |
| g711_ulaw                |      215 |     1.000 |
| amr_nb                   |      220 |     1.000 |
| opus_voice               |      217 |     1.000 |
| opus_voice:bitrate=12000 |      216 |     1.000 |
| mp3_64k                  |      218 |     1.000 |
| resample_8k              |      217 |     1.000 |
| amr_nb+loss=5            |      215 |     1.000 |
| noise:snr=15,kind=pink   |      200 |     1.000 |
| noise:snr=5,kind=pink    |      189 |     1.000 |

Por canal, «real» con umbral 0.01 (oráculo):
| canal                    |   n_pred |   acierto |
|:-------------------------|---------:|----------:|
| clean                    |      140 |     1.000 |
| g711_ulaw                |      123 |     1.000 |
| amr_nb                   |       27 |     1.000 |
| opus_voice               |      107 |     1.000 |
| opus_voice:bitrate=12000 |       71 |     1.000 |
| mp3_64k                  |      125 |     1.000 |
| resample_8k              |      110 |     1.000 |
| amr_nb+loss=5            |       39 |     1.000 |
| noise:snr=15,kind=pink   |      114 |     1.000 |
| noise:snr=5,kind=pink    |       79 |     0.992 |

### tropa-voice-mini: calibración cruzada (Platt en un conjunto, veredicto en el otro, p=0,5)
| ajuste     | aplicado a   | veredicto   |   n_pred |   acierto 50/50 |   IC95_inf |   peor canal |
|:-----------|:-------------|:------------|---------:|----------------:|-----------:|-------------:|
| hispaspoof | voxenes      | generado    |     1452 |           0.995 |      0.984 |        0.985 |
| hispaspoof | voxenes      | real        |      818 |           0.960 |      0.941 |        0.892 |
| voxenes    | hispaspoof   | generado    |      722 |           0.996 |      0.990 |        0.986 |
| voxenes    | hispaspoof   | real        |      698 |           0.999 |      0.995 |        0.986 |

