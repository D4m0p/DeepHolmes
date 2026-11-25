# mms300m-antideepfake: ¿pasa el criterio de calibración? (2026-11-23)

### mms300m-antideepfake: HISPASpoof
- cal: 158 archivos; test: 142 archivos (70 reales, 72 sintéticos), 568 filas (archivo x canal). Platt a=0.434 b=0.764.
- AUROC limpio (test, n=142): 0.999
- Umbrales buscados en cal: low=None high=0.62; tras la compuerta en test: low=None high=None (desactivado: {'low': 'no cumple en cal', 'high': 'no cumple en test'})

**Veredicto «Parece generado» en test, umbral oráculo (elegido en test: cota optimista).** Mejor IC95 inferior:
|   umbral |   n_pred |   acierto |   IC95_inf |   peor_canal | cumple   |
|---------:|---------:|----------:|-----------:|-------------:|:---------|
|    0.930 |      185 |     1.000 |      1.000 |        1.000 | True     |
|    0.950 |      169 |     1.000 |      1.000 |        1.000 | True     |
|    0.960 |      156 |     1.000 |      1.000 |        1.000 | True     |

**Veredicto «Parece real» en test, umbral oráculo (elegido en test: cota optimista).** Mejor IC95 inferior:
|   umbral |   n_pred |   acierto |   IC95_inf |   peor_canal | cumple   |
|---------:|---------:|----------:|-----------:|-------------:|:---------|
|    0.210 |      227 |     0.901 |      0.865 |        0.764 | False    |
|    0.230 |      231 |     0.899 |      0.863 |        0.755 | False    |
|    0.220 |      230 |     0.898 |      0.863 |        0.755 | False    |

Por canal, «generado» con umbral 0.93 (oráculo):
| canal                    |   n_pred |   acierto |
|:-------------------------|---------:|----------:|
| clean                    |       57 |     1.000 |
| opus_voice:bitrate=12000 |       63 |     1.000 |
| amr_nb+loss=5            |       51 |     1.000 |
| noise:snr=5,kind=pink    |       14 |     1.000 |

Por canal, «real» con umbral 0.21 (oráculo):
| canal                    |   n_pred |   acierto |
|:-------------------------|---------:|----------:|
| clean                    |       67 |     1.000 |
| opus_voice:bitrate=12000 |       19 |     1.000 |
| amr_nb+loss=5            |       54 |     0.964 |
| noise:snr=5,kind=pink    |       87 |     0.764 |

### mms300m-antideepfake: VoxENES
- cal: 223 archivos; test: 227 archivos (76 reales, 151 sintéticos), 908 filas (archivo x canal). Platt a=0.324 b=0.629.
- AUROC limpio (test, n=227): 0.999
- Umbrales buscados en cal: low=0.14 high=0.71; tras la compuerta en test: low=0.14 high=None (desactivado: {'high': 'no cumple en test'})

**Veredicto «Parece generado» en test, umbral oráculo (elegido en test: cota optimista).** Mejor IC95 inferior:
|   umbral |   n_pred |   acierto |   IC95_inf |   peor_canal | cumple   |
|---------:|---------:|----------:|-----------:|-------------:|:---------|
|    0.940 |      112 |     1.000 |      1.000 |        1.000 | True     |
|    0.900 |      296 |     0.974 |      0.948 |        0.942 | True     |
|    0.920 |      246 |     0.976 |      0.948 |        0.951 | True     |

**Veredicto «Parece real» en test, umbral oráculo (elegido en test: cota optimista).** Mejor IC95 inferior:
|   umbral |   n_pred |   acierto |   IC95_inf |   peor_canal | cumple   |
|---------:|---------:|----------:|-----------:|-------------:|:---------|
|    0.140 |       74 |     0.919 |      0.875 |        1.000 | True     |
|    0.130 |       12 |     0.956 |      0.840 |      nan     | False    |
|    0.150 |      130 |     0.844 |      0.801 |        0.614 | False    |

Por canal, «generado» con umbral 0.94 (oráculo):
| canal                    |   n_pred |   acierto |
|:-------------------------|---------:|----------:|
| clean                    |       50 |     1.000 |
| opus_voice:bitrate=12000 |       54 |     1.000 |
| amr_nb+loss=5            |        8 |     1.000 |
| noise:snr=5,kind=pink    |        0 |   nan     |

Por canal, «real» con umbral 0.14 (oráculo):
| canal                    |   n_pred |   acierto |
|:-------------------------|---------:|----------:|
| clean                    |       44 |     1.000 |
| opus_voice:bitrate=12000 |        1 |     1.000 |
| amr_nb+loss=5            |        3 |     1.000 |
| noise:snr=5,kind=pink    |       26 |     0.730 |

### mms300m-antideepfake: ambos juntos
- cal: 381 archivos; test: 369 archivos (146 reales, 223 sintéticos), 1476 filas (archivo x canal). Platt a=0.367 b=0.723.
- AUROC limpio (test, n=369): 0.998
- Umbrales buscados en cal: low=0.11 high=0.67; tras la compuerta en test: low=None high=None (desactivado: {'low': 'no cumple en test', 'high': 'no cumple en test'})

**Veredicto «Parece generado» en test, umbral oráculo (elegido en test: cota optimista).** Mejor IC95 inferior:
|   umbral |   n_pred |   acierto |   IC95_inf |   peor_canal | cumple   |
|---------:|---------:|----------:|-----------:|-------------:|:---------|
|    0.960 |       86 |     1.000 |      1.000 |        1.000 | True     |
|    0.940 |      406 |     0.989 |      0.975 |        0.975 | True     |
|    0.930 |      445 |     0.986 |      0.972 |        0.969 | True     |

**Veredicto «Parece real» en test, umbral oráculo (elegido en test: cota optimista).** Mejor IC95 inferior:
|   umbral |   n_pred |   acierto |   IC95_inf |   peor_canal | cumple   |
|---------:|---------:|----------:|-----------:|-------------:|:---------|
|    0.110 |       66 |     0.906 |      0.844 |        1.000 | False    |
|    0.120 |      183 |     0.870 |      0.831 |        0.648 | False    |
|    0.150 |      324 |     0.847 |      0.819 |        0.663 | False    |

Por canal, «generado» con umbral 0.96 (oráculo):
| canal                    |   n_pred |   acierto |
|:-------------------------|---------:|----------:|
| clean                    |       46 |     1.000 |
| opus_voice:bitrate=12000 |       36 |     1.000 |
| amr_nb+loss=5            |        4 |     1.000 |
| noise:snr=5,kind=pink    |        0 |   nan     |

Por canal, «real» con umbral 0.11 (oráculo):
| canal                    |   n_pred |   acierto |
|:-------------------------|---------:|----------:|
| clean                    |       46 |     1.000 |
| opus_voice:bitrate=12000 |        1 |     1.000 |
| amr_nb+loss=5            |        3 |     1.000 |
| noise:snr=5,kind=pink    |       16 |     0.543 |

### mms300m-antideepfake: calibración cruzada (Platt en un conjunto, veredicto en el otro, p=0,5)
| ajuste     | aplicado a   | veredicto   |   n_pred |   acierto 50/50 |   IC95_inf |   peor canal |
|:-----------|:-------------|:------------|---------:|----------------:|-----------:|-------------:|
| hispaspoof | voxenes      | generado    |      506 |           0.821 |      0.785 |        0.677 |
| hispaspoof | voxenes      | real        |      402 |           0.773 |      0.754 |        0.535 |
| voxenes    | hispaspoof   | generado    |      278 |           0.878 |      0.850 |        0.694 |
| voxenes    | hispaspoof   | real        |      290 |           0.855 |      0.813 |        0.686 |

