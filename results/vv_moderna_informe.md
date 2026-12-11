# Clonación moderna (F5-TTS, XTTS-v2) frente a tropa-voice-mini, regla de la app, sin reajuste

**Aviso:** los resultados de F5-TTS salen de solo 24 clips de 20 hablantes (1 o 2 por hablante); no son una tasa de acierto general hasta correr la prueba grande en Kaggle.

Clones: clon_f5-tts-spanish 24, clon_xtts-v2 60; voces de referencia de hablantes de MLS español (test). Reales de comparación: 154 audios largos de results/vv_largos_scores.csv. Regla de la app: media de Platt sobre ventanas de 4 s con paso de 2 s en los primeros 30 s; «generado» si p >= 0,5. «primera» = regla anterior (solo los primeros 4 s), como referencia.

| Canal | Grupo | Marcados «generado» (app) | Marcados «generado» (primera) | AUROC frente a reales (app) |
|---|---|---|---|---|
| clean | reales | 0.000 | 0.000 | — |
| clean | clon_f5-tts-spanish | 1.000 | 1.000 | 1.000 |
| clean | clon_xtts-v2 | 1.000 | 1.000 | 1.000 |
| clean | falsos ya conocidos (vv_largos) | 1.000 | 1.000 | 1.000 |
| opus_voice:bitrate=12000 | reales | 0.006 | 0.006 | — |
| opus_voice:bitrate=12000 | clon_f5-tts-spanish | 1.000 | 1.000 | 1.000 |
| opus_voice:bitrate=12000 | clon_xtts-v2 | 1.000 | 1.000 | 1.000 |
| opus_voice:bitrate=12000 | falsos ya conocidos (vv_largos) | 1.000 | 1.000 | 1.000 |
| amr_nb+loss=5 | reales | 0.045 | 0.065 | — |
| amr_nb+loss=5 | clon_f5-tts-spanish | 1.000 | 0.958 | 1.000 |
| amr_nb+loss=5 | clon_xtts-v2 | 1.000 | 1.000 | 1.000 |
| amr_nb+loss=5 | falsos ya conocidos (vv_largos) | 1.000 | 1.000 | 1.000 |

Clean, por modelo: puntaje medio (fake_score, media de ventanas), mínimo, y clones que pasan por reales:
- clon_f5-tts-spanish: media 3.63, mín 2.78, pasan por reales 0 de 24.
- clon_xtts-v2: media 3.63, mín 3.54, pasan por reales 0 de 60.
