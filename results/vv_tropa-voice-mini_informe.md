# tropa-voice-mini: verificación independiente (sin reajuste)
- Platt (cal HISPASpoof+VoxENES, 381 archivos, 10 canales): a=2.222 b=2.560; umbrales buscados en cal: low=0.5 high=0.5
- Conjunto nuevo: 364 archivos (154 reales, 210 sintéticos), canales: 10

## Discriminación por canal (IC95 bootstrap por archivo)
| canal                    |   AUROC | IC95        |   EER % |
|:-------------------------|--------:|:------------|--------:|
| clean                    |   1.000 | 1.000-1.000 |   0.000 |
| g711_ulaw                |   1.000 | 1.000-1.000 |   0.000 |
| amr_nb                   |   1.000 | 1.000-1.000 |   0.000 |
| opus_voice               |   1.000 | 1.000-1.000 |   0.000 |
| opus_voice:bitrate=12000 |   1.000 | 1.000-1.000 |   0.000 |
| mp3_64k                  |   1.000 | 1.000-1.000 |   0.000 |
| resample_8k              |   1.000 | 1.000-1.000 |   0.000 |
| amr_nb+loss=5            |   1.000 | 1.000-1.000 |   0.000 |
| noise:snr=15,kind=pink   |   1.000 | 1.000-1.000 |   0.000 |
| noise:snr=5,kind=pink    |   0.997 | 0.994-0.999 |   3.290 |

## Veredictos con los umbrales fijados en cal (sin reajustar)
- «Parece generado» (umbral 0.5): n_pred=2135, acierto 50/50=0.971, IC95 inf=0.957, peor canal=0.917 -> **CUMPLE** (IC inf >= 0,85 y canal >= 0,80 con >= 30)

| canal                    |   n_pred |   acierto |
|:-------------------------|---------:|----------:|
| clean                    |      209 |     1.000 |
| g711_ulaw                |      213 |     0.981 |
| amr_nb                   |      224 |     0.917 |
| opus_voice               |      211 |     0.994 |
| opus_voice:bitrate=12000 |      211 |     0.994 |
| mp3_64k                  |      214 |     0.975 |
| resample_8k              |      213 |     0.981 |
| amr_nb+loss=5            |      221 |     0.933 |
| noise:snr=15,kind=pink   |      206 |     1.000 |
| noise:snr=5,kind=pink    |      213 |     0.949 |

- «Parece real» (umbral 0.5): n_pred=1505, acierto 50/50=0.995, IC95 inf=0.992, peor canal=0.976 -> **CUMPLE** (IC inf >= 0,85 y canal >= 0,80 con >= 30)

| canal                    |   n_pred |   acierto |
|:-------------------------|---------:|----------:|
| clean                    |      155 |     0.995 |
| g711_ulaw                |      151 |     1.000 |
| amr_nb                   |      140 |     1.000 |
| opus_voice               |      153 |     1.000 |
| opus_voice:bitrate=12000 |      153 |     1.000 |
| mp3_64k                  |      150 |     1.000 |
| resample_8k              |      151 |     1.000 |
| amr_nb+loss=5            |      143 |     1.000 |
| noise:snr=15,kind=pink   |      158 |     0.981 |
| noise:snr=5,kind=pink    |      151 |     0.976 |

## Por generador / fuente de reales (tasas de veredicto)
| origen      |   label |   archivos |   % «generado» (todos los canales) |   % «real» (todos) |   % «generado» (clean) |   % «real» (clean) |   puntaje medio clean |
|:------------|--------:|-----------:|-----------------------------------:|-------------------:|-----------------------:|-------------------:|----------------------:|
| kokoro      |       1 |        150 |                              100.0 |                0.0 |                  100.0 |                0.0 |                   3.7 |
| mms-tts     |       1 |         60 |                               98.3 |                1.7 |                   98.3 |                1.7 |                   3.6 |
| real_fleurs |       0 |         84 |                                3.0 |               97.0 |                    0.0 |              100.0 |                  -3.4 |
| real_mls    |       0 |         70 |                                2.9 |               97.1 |                    0.0 |              100.0 |                  -3.5 |

| generador                       |   n fake |   AUROC vs todas las reales (clean) |
|:--------------------------------|---------:|------------------------------------:|
| kokoro                          |      150 |                               1.000 |
| mms-tts                         |       60 |                               1.000 |
| todas las falsas vs real_mls    |      210 |                               1.000 |
| todas las falsas vs real_fleurs |      210 |                               1.000 |

## Atajos: ¿explican la clase o el puntaje la duración, el nivel, la frecuencia de origen, el piso de ruido o el contenido en alta frecuencia?
(clean; AUROC 0,5 = sin información; los rasgos orig_* son del audio antes de normalizar)
| rasgo         |   AUROC del rasgo solo |   Spearman con puntaje (reales) |   Spearman con puntaje (falsas) |
|:--------------|-----------------------:|--------------------------------:|--------------------------------:|
| orig_dur_s    |                  0.200 |                          -0.075 |                           0.155 |
| orig_rms_db   |                  0.600 |                          -0.131 |                          -0.009 |
| orig_sr       |                  0.857 |                         nan     |                          -0.272 |
| piso_ruido_db |                  0.521 |                           0.223 |                          -0.342 |
| hf_ratio      |                  0.680 |                          -0.506 |                          -0.296 |

