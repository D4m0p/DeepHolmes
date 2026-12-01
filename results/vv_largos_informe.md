# Audios largos: primera ventana frente a varias ventanas (tropa-voice-mini, sin reajuste)

484 audios (154 reales); ventanas de 4,04 s con paso de 2 s; media de 4.0 ventanas por audio. Acierto = proporción bien clasificada con p >= 0,5 «generado», p < 0,5 «real».

| Canal | Regla | Reales bien («real») | Falsos bien («generado») | Peor grupo de falsos |
|---|---|---|---|---|
| clean | primera | 1.000 | 1.000 | clon_kokoro 1.000 |
| clean | media | 1.000 | 1.000 | clon_kokoro 1.000 |
| clean | mediana | 1.000 | 1.000 | clon_kokoro 1.000 |
| clean | top30 | 1.000 | 1.000 | clon_kokoro 1.000 |
| clean | maximo | 0.994 | 1.000 | clon_kokoro 1.000 |
| clean | minimo | 1.000 | 0.994 | mms-tts 0.967 |
| opus_voice:bitrate=12000 | primera | 0.994 | 1.000 | clon_kokoro 1.000 |
| opus_voice:bitrate=12000 | media | 0.994 | 1.000 | clon_kokoro 1.000 |
| opus_voice:bitrate=12000 | mediana | 0.994 | 1.000 | clon_kokoro 1.000 |
| opus_voice:bitrate=12000 | top30 | 0.968 | 1.000 | clon_kokoro 1.000 |
| opus_voice:bitrate=12000 | maximo | 0.922 | 1.000 | clon_kokoro 1.000 |
| opus_voice:bitrate=12000 | minimo | 1.000 | 0.997 | mms-tts 0.983 |
| amr_nb+loss=5 | primera | 0.935 | 1.000 | clon_kokoro 1.000 |
| amr_nb+loss=5 | media | 0.955 | 1.000 | clon_kokoro 1.000 |
| amr_nb+loss=5 | mediana | 0.955 | 1.000 | clon_kokoro 1.000 |
| amr_nb+loss=5 | top30 | 0.857 | 1.000 | clon_kokoro 1.000 |
| amr_nb+loss=5 | maximo | 0.799 | 1.000 | clon_kokoro 1.000 |
| amr_nb+loss=5 | minimo | 0.994 | 1.000 | clon_kokoro 1.000 |
