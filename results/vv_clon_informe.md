# Voces clonadas (OpenVoice v2) frente a tropa-voice-mini, sin reajuste

120 clones con OpenVoice v2 (sin marca de agua): 60 con voz base de Kokoro y 60 de voz humana real convertida al timbre de otra persona (20 hablantes de MLS como objetivo), frente a 154 reales del conjunto de verificación. Los dos grupos se marcan igual; se informan juntos. Platt y corte 0,5 de la app.

| Canal | Clones marcados «generado» | Reales marcados «generado» | AUROC clones vs reales |
|---|---|---|---|
| clean | 1.00 | 0.00 | 1.000 |
| g711_ulaw | 1.00 | 0.02 | 1.000 |
| amr_nb | 1.00 | 0.09 | 1.000 |
| opus_voice | 1.00 | 0.01 | 1.000 |
| opus_voice:bitrate=12000 | 1.00 | 0.01 | 1.000 |
| mp3_64k | 1.00 | 0.03 | 1.000 |
| resample_8k | 1.00 | 0.02 | 1.000 |
| amr_nb+loss=5 | 1.00 | 0.07 | 1.000 |
| noise:snr=15,kind=pink | 1.00 | 0.00 | 1.000 |
| noise:snr=5,kind=pink | 0.99 | 0.05 | 0.999 |

Clean: puntaje medio de los clones 3.63 (mín 3.46); clones por debajo del corte 0,5 (pasan por reales): 0 de 120.
