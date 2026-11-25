# Verificación independiente de voz: tropa-voice-mini (2026-11-25)

Estado: **tropa-voice-mini completo (10 canales)**. Las corridas de referencia (MMS, W2V2-AASIST, AASIST) quedaron **incompletas** porque el equipo se reinició; ver "Pendiente" al final. Nada fue commiteado.

## Recomendación
**Adoptar tropa-voice-mini en DeepHolmes con reservas** (veredictos «Parece generado» y «Parece real» activos con umbral p=0,5 sobre Platt a=2,222, b=2,560; sin abstención en el rango probado), con estas condiciones: (1) aviso visible de que la validación cubre solo TTS de código abierto y audio de lectura de 4 s, (2) mostrar que el modelo no ha sido probado con clonación de voz moderna ni con audio real de redes, (3) re-verificar cuando haya acceso a Deepfake-Eval-2024 de audio. Licencia Apache-2.0 (uso permitido en la herramienta pública). Motivo: aprueba con holgura un conjunto que no pudo estar en su entrenamiento (generadores y reales distintos), no se explica por atajos triviales, y bajo los 10 canales. Límite honesto: n=154 reales y 210 falsas de solo 2 generadores; no es evidencia sobre clonación de voz, que no se probó.

## Método
- **Reales** (154, CC-BY-4.0, distintos de los reales de HISPASpoof y VoxENES): 70 de `facebook/multilingual_librispeech` español (test, 4 por hablante como máximo, 20 hablantes) y 84 de `google/fleurs` es_419 (test, un archivo por frase). Descargados de los repositorios oficiales.
- **Falsas** (210), generadores que no están en HISPASpoof (elevenlabs, f5-tts, fish-speech, xtts-v1/v2, your-tts) ni en VoxENES (chatterbox_ml, cosyvoice3, qwen3_tts):
  - Kokoro-82M v1.0 (hexgrad, Apache-2.0), 150 archivos, voces `ef_dora`, `em_alex`, `em_santa` (50 cada una).
  - MMS-TTS spa (facebook/mms-tts-spa, VITS, CC-BY-NC-4.0, solo evaluación), 60 archivos, una voz, semilla fija por archivo.
  - Textos: frases únicas de FLEURS es_419 `train.tsv`/`dev.tsv` (solo el texto), sin ninguna de `test.tsv`. Ningún texto de las falsas es de los reales.
  - Piper (VITS, 48 archivos) se mantiene como control aparte (`results/control_piper.txt`).
  - **No se hizo clonación de voz**: ni Kokoro ni MMS clonan, y XTTS está en HISPASpoof. Sigue pendiente un generador con clonación reciente, ejecutable en CPU.
- **Manifiesto** `data/voz_verificacion/manifest.csv`: archivo, etiqueta, fuente, modelo, versión, licencia, voz, hablante, texto, frecuencia de origen, duración y nivel originales, piso de ruido y proporción de alta frecuencia.
- **Normalización idéntica** para todos (`scripts/vv_construir.py`): 16 kHz mono, recorte de silencio inicial y final (-40 dB), primeras 64600 muestras (la ventana que ven los detectores, así la duración queda igualada exactamente) y RMS fijo a -26 dBFS. Los reales de MLS vienen en Opus y los de FLEURS en WAV; las falsas nacen en 24 kHz (Kokoro) o 16 kHz (MMS).
- **Sin reajuste**: Platt y umbrales de la calibración de HISPASpoof+VoxENES (cal, 381 archivos, 10 canales) con el criterio de `dflab.app.calibrate` (importado, sin editar). Un solo detector (p1=p2). Umbral de «generado» y de «real» buscado en cal: 0,5 y 0,5. Mismos 10 canales de siempre. Bootstrap por archivo (1000 remuestreos, semilla 0).
- Código: `scripts/vv_generar_fakes.py`, `vv_construir.py`, `vv_evaluar.py`, `vv_informe.py`, `vv_cola.sh`; informe completo en `results/vv_tropa-voice-mini_informe.md`; puntajes en `results/vv_tropa-voice-mini_scores.csv`.

## Resultados de tropa-voice-mini (n=364 archivos: 154 reales, 210 falsas; 10 canales)
**Discriminación** (AUROC con IC95 por archivo): 1,000 (1,000-1,000) en clean, G.711, AMR-NB, Opus, Opus 12 kbps, MP3 64k, 8 kHz, AMR-NB+pérdida y ruido 15 dB; 0,997 (0,994-0,999) y EER 3,3% en ruido 5 dB. EER 0,0% en los otros nueve canales.

**Veredictos con los umbrales fijados antes** (acierto con clases al 50/50, IC95 inferior por bootstrap por archivo):
| Veredicto | Casos | Acierto | IC95 inferior | Peor canal | Criterio |
|---|---|---|---|---|---|
| «Parece generado» | 2135 | 0,971 | 0,957 | 0,917 (AMR-NB) | CUMPLE |
| «Parece real» | 1505 | 0,995 | 0,992 | 0,976 (ruido 5 dB) | CUMPLE |

Por canal, «generado»: 1,000 clean y ruido 15 dB; 0,994 Opus; 0,981 G.711 y 8 kHz; 0,975 MP3; 0,949 ruido 5 dB; 0,933 AMR-NB+pérdida; 0,917 AMR-NB. Por canal, «real»: 1,000 en siete canales, 0,995 clean, 0,981 ruido 15 dB, 0,976 ruido 5 dB. Todos los canales con n_pred >= 140, por encima de 0,80.

**Por generador / fuente** (clean; todos los canales entre paréntesis): Kokoro 100% marcado «generado» (100%); MMS-TTS 98,3% (98,3%); reales FLEURS 0% marcadas «generado» (3,0%); reales MLS 0% (2,9%). AUROC por generador contra todas las reales: Kokoro 1,000 (n=150), MMS-TTS 1,000 (n=60); todas las falsas contra MLS 1,000 y contra FLEURS 1,000.

**Atajos** (clean, rasgos medidos antes de normalizar; AUROC del rasgo solo / Spearman con el puntaje en reales y falsas):
| Rasgo | AUROC solo | Spearman reales | Spearman falsas |
|---|---|---|---|
| duración original | 0,200 | -0,08 | 0,16 |
| RMS original | 0,600 | -0,13 | -0,01 |
| frecuencia de origen | 0,857 | no definida (todas 16 kHz) | -0,27 |
| piso de ruido | 0,521 | 0,22 | -0,34 |
| alta frecuencia (>4 kHz) | 0,680 | -0,51 | -0,30 |
- La duración queda igualada (todas 4,04 s) y el nivel fijo; los rasgos originales siguen separando algo las clases (la frecuencia de origen la separa casi del todo, 0,857), pero **el puntaje no depende de ella**: MMS-TTS nace en 16 kHz igual que los reales y se detecta igual (AUROC 1,000, 98,3% marcado), y la correlación del puntaje con cada rasgo es débil dentro de cada clase. Excepción a vigilar: dentro de los reales, el puntaje correlaciona -0,51 con la proporción de alta frecuencia (menos señal en alta frecuencia, más «real»), un indicio de que parte de la señal podría ser espectral; con n=154 es una pista, no una conclusión.
- No se probó que MLS (Opus) frente a FLEURS (WAV) cambie el resultado: ambos dan AUROC 1,000.

## Control Piper (48 archivos, 4 voces VITS, ya antes del conjunto nuevo)
AUROC 0,985 frente a las reales de VoxENES; 46/48 marcadas «generado» con el Platt de VoxENES; 3/76 reales marcadas «generado»; las voces es_ES-davefx y es_ES-sharvard (puntajes intermedios) fallan 2 veces. Es la señal más débil: un generador de calidad media se acerca al borde.

## Lo que esto NO demuestra
- Solo dos generadores (VITS de MMS, StyleTTS2 de Kokoro), ambos TTS de texto sin clonación; las falsas de Kokoro saturan el puntaje (~3,7), igual que las de HISPASpoof y VoxENES. No se probó clonación de voz, voz convertida (VC), ni audio real de redes sociales.
- Audio de lectura limpio (audiolibros y frases leídas). En Deepfake-Eval-2024 un detector de la misma época (MMS-300M-AntiDeepfake) tiene EER 32,8%: estos detectores pueden caer fuera de distribución. No se evaluó tropa ahí.
- Una sola ventana de 4 s por archivo; el autor promedia el 30% superior de ventanas de 6 s. Los clips largos de DeepHolmes necesitarían la misma política de ventanas.
- n pequeño: 154 reales (20 hablantes MLS) y 210 falsas de 2 generadores. IC95 por archivo; las falsas del mismo generador y voz están correlacionadas.

## Pendiente (referencias), reanudable
La cola `scripts/vv_cola.sh` (reanudable por canal; los puntajes ya escritos no se repiten) estaba corriendo MMS, W2V2-AASIST y AASIST cuando se reinició el equipo. Al reiniciar: `cd ~/deepfake-lab && nohup scripts/vv_cola.sh > logs/vv_cola.log 2>&1 &` (usa 4 hilos). Luego `PYTHONPATH=src python scripts/vv_informe.py mms300m-antideepfake w2v2-aasist aasist`. Al cierre de esta nota estaban hechos: tropa (10 canales) y MMS (clean, Opus 12 kbps, AMR-NB+pérdida; falta ruido 5 dB). W2V2-AASIST y AASIST no se habían empezado.
