## Voz: búsqueda de un detector mejor (2026-11-23)

Para fusionar en NOTAS.md. Resumen: **tropa-voice-mini** (Apache-2.0) pasa el criterio de calibración de la interfaz con holgura en nuestras dos muestras, pero **no se puede descartar contaminación ni un atajo** (datos de entrenamiento no divulgados, separación casi perfecta). Recomendación: **no adoptar todavía; verificar primero con datos propios no vistos** (detalle al final).

### Estudio de candidatos (fuentes revisadas el 2026-11-23)
Todos los pesos de la tabla están en la organización SpeechAntiSpoofingBenchmarks (la misma de AASIST y W2V2-AASIST, con enlace al autor original). Para los dos evaluados se descargó el repositorio **oficial del autor**, no la copia.

| Modelo | Fuente / licencia | Entrenamiento | Tamaño | CPU | Riesgo de contaminación frente a HISPASpoof / VoxENES |
|---|---|---|---|---|---|
| **tropa-voice-mini** (wasitaigenerated.com, 2026) | `wasitaigeneratedcom/ai-voice-detector-small`, **Apache-2.0** | **No divulgado**. XLS-R 300M + cabeza SLS | 316 M, 1,26 GB | ~0,6 s por ventana de 4 s con 4 hilos | **No evaluable**: HISPASpoof (2025) es público y el modelo es de 2026; su tabla de arena da HABLA 0,38% EER |
| **MMS-300M-AntiDeepfake** (NII, 2025) | `nii-yamagishilab/mms-300m-anti-deepfake`, **CC BY-NC-SA 4.0 (no comercial)** | 56 k h reales + 18 k h falsas (ASVspoof 2019/21/5, MLAAD, CFAD, DFADD, HABLA, SpoofCeleb, CodecFake, VoxCeleb, MLS...). Paper arXiv 2506.21090 | 317 M, 1,27 GB | igual | Los generadores de VoxENES (chatterbox, cosyvoice3, qwen3) son posteriores al entrenamiento; HISPASpoof también. Pero las reales podrían solapar con MLS/CommonVoice. Su README prohíbe evaluar en esos corpus de entrenamiento (no son los nuestros) |
| Pellav3 (Sadanie, nov-2026) | `Sadanie/pellav3-audio-deepfake-detector`, MIT | No divulgado; XLS-R 1B + w2v-BERT 2.0 | 1,54 B, 6,3 GB | pesado | Alto: separa J-SPAW_LA a 0% EER; no se probó |
| Thaki-VoiceSpoof-W2V2-Large | ThakiCloud, Apache-2.0 | ASVspoof 5 (train) | 316 M | ok | Bajo, pero ASV19 EER 37%, ASV5 con otra métrica; no se probó |
| SpoofSUPERB-XLSR (Ali et al. 2026) | issflab, Apache-2.0 | ASVspoof 2019 LA | 318 M | ok | Mismo dominio que nuestros dos modelos actuales: se espera lo mismo (ASV5 14%, In-the-Wild 18% EER); no se probó |
| XLSR-SLS / Nes2Net | MIT | ASVspoof 2019 LA | ~300 M | ok | Mismo problema (In-the-Wild 7-8% EER, ASV5 19-22%); no se probó |
| DF Arena 500M / 1B | licencia "other" (sin texto claro) | no verificado | 0,5-1 B | lento | No usable sin licencia clara |
| Forensics-XLSR-Wild, SONAR-Full, XLSR-Nes2Net-LA, NII-SLT26-* | CC-BY-NC-4.0 | varios | 0,3 B | ok | No comercial; no se probó |
| Spectra-AASIST3 (lab260/AASIST3) | **CC-BY-NC-4.0** (no Apache como decía NOTAS) | ASVspoof; su card indica que los pesos publicados no son los del paper | 0,3 B | ok | Sospecha de contaminación ya anotada; no se probó |
| Codecfake+ / CSAM | sin pesos publicados (solo conjunto de datos, MIT) | - | - | - | No hay checkpoint |

Elegidos: tropa-voice-mini (única opción permisiva con 2026 y evidencia de generalización amplia en la arena: In-the-Wild 1,3%, HABLA 0,4%, ASV5 12,2% EER) y MMS-300M-AntiDeepfake (datos de entrenamiento documentados; sirve de referencia, pero es no comercial).

### Implementación
- `src/dflab/detectors_ssl.py` (archivo nuevo, sin tocar `detectors.py`): `TorchDetector` con la misma interfaz `score()` y la misma ventana (primeras 64600 muestras a 16 kHz, repetidas si es corta). tropa: arquitectura copiada de su `detector.py` oficial; puntaje = logit de IA, probabilidad con su calibración propia. MMS: los pesos oficiales vienen en formato fairseq; se renombran a `transformers.Wav2Vec2Model` (prueba de nombres en `tests/test_detectors_ssl.py`; no se pudo comparar contra fairseq, que no instala en Python 3.14, así que la prueba de que la conversión es correcta es indirecta: separa claramente reales y falsas). Puntaje = logit(falso) - logit(real).
- Uso: `python -m dflab.detectors_ssl run|report --model tropa-voice-mini|mms300m-antideepfake [--dataset voxenes]` (envuelve `eval_audio` sin modificarlo; `scripts/run_voz_ssl.sh`). Tope de 4 hilos. Los modelos viven en `models/tropa-voice-mini/` y `models/mms300m-antideepfake/`.
- Misma muestra que W2V2-AASIST: HISPASpoof 150+150 (300 archivos, test n=142: 70 reales, 72 sintéticas) y VoxENES 150+300 (450, test n=227: 76 reales, 151 sintéticas), misma división cal/test. Nota: tropa se evaluó en los **10 canales**; MMS solo en **4** (clean, opus 12 kbps, AMR-NB+pérdida, ruido 5 dB) por tiempo de CPU (~5 min por canal y conjunto).
- La corrida de `amr_nb` en `logs/voz_cola.log` marca 73393 s de detector: la laptop se suspendió; el resultado es válido.

### Resultados (mitad test; IC95 por bootstrap; con n=142 / n=227 archivos los IC son anchos)
EER (IC95) en limpio y AUROC por canal. Referencias previas: AASIST 0,60 y W2V2 0,54 en VoxENES; AASIST 0,69 y W2V2 0,80 en HISPASpoof.

| | HISPASpoof limpio | VoxENES limpio | Peor canal HISPASpoof | Peor canal VoxENES |
|---|---|---|---|---|
| **tropa-voice-mini** | EER 0,0% (0,0-0,0), AUROC 1,00 | EER 0,3% (0-2,5), AUROC 1,00 | ruido 5 dB: EER 1,4% (0-4,9) | ruido 5 dB: EER 9,6% (4,6-12,3), AUROC 0,98 |
| MMS-300M-AntiDeepfake | EER 0,7% (0-4,2), AUROC 1,00 | EER 2,0% (0-3,1), AUROC 1,00 | ruido 5 dB: EER 23,2% (17,6-32,5), AUROC 0,81 | ruido 5 dB: EER 39,9% (31,7-45,1), AUROC 0,65 |

- Por generador (limpio): AUROC 1,00 en los 6 de HISPASpoof (n=7-15 cada uno, incluidos YourTTS y F5-TTS, donde AASIST estaba al azar) y en los 3 de VoxENES (n=47-54).
- tropa, canales: AUROC >= 0,98 en los 10 (HISPASpoof+VoxENES juntos, n=369). Con τ de limpio hay descalibración leve en Opus 12 kbps / AMR-NB (FPR 6-11% en VoxENES) y ruido 5 dB (FNR 32% en HISPASpoof); Platt por conjunto lo corrige.
- MMS: AUROC 0,97-0,98 en opus 12 kbps y AMR-NB+pérdida; el umbral de limpio da FPR 81% (opus 12 kbps) y 36% (AMR-NB+pérdida) en VoxENES.

### Criterio de calibración (importando `dflab.app.calibrate`, sin modificarlo)
Platt ajustado en `cal` (todos los canales), búsqueda de umbrales en `cal` y compuerta en `test`, con p1 = p2 (un solo detector); bootstrap de archivos. Script: `scripts/voz_bar.py`; informes `results/<modelo>_bar.md`.

| Detector (canales) | Conjunto | Compuerta (test) | «Parece generado»: acierto 50/50 (IC95 inf., casos) | «Parece real»: acierto 50/50 (IC95 inf., casos) |
|---|---|---|---|---|
| tropa (10) | HISPASpoof | **pasa**, sin abstención | 1,000 (1,000; 716) | 0,995 (0,987; 704) |
| tropa (10) | VoxENES | **pasa**, sin abstención | 0,985 (0,969; 1484) | 0,976 (0,964; 786) |
| tropa (10) | ambos | **pasa**, sin abstención | 0,993 (0,984; 2191) | 0,978 (0,968; 1499) |
| MMS (4) | HISPASpoof / ambos | **no pasa** (ni «generado» ni «real») | - | - |
| MMS (4) | VoxENES | solo «real» pasa (acierto 0,919, IC inf. 0,875; 74 casos), abstiene 92% | no pasa | |

- Peor canal de tropa con umbrales por conjunto: >= 0,96 en «real» y >= 0,98 en «generado»; el límite por canal (0,80) se cumple con holgura.
- Calibración cruzada (Platt de un conjunto aplicado al otro, p=0,5, test): tropa HISPASpoof->VoxENES «generado» 0,995 (IC inf. 0,984), «real» 0,960 (0,941; peor canal 0,892); VoxENES->HISPASpoof «generado» 0,996 (0,990), «real» 0,999 (0,995). MMS (4 canales): 0,77-0,88, IC inf. 0,75-0,85: no pasa.
- Límites de esta cifra: cal y test salen de los mismos generadores, y la muestra de test tiene 70-76 reales y 72-151 sintéticas por conjunto (un solo IC95 inferior de 0,97 no cubre generadores nuevos ni hablantes nuevos).

### Control independiente (Piper, no está en ninguna muestra; `scripts/control_piper.py`, `results/control_piper.txt`)
48 frases (4 voces VITS en español, generadas localmente) contra las 76 reales de VoxENES test.
- tropa: AUROC 0,985; con Platt de VoxENES, 46/48 marcadas «generado» y 3/76 reales marcadas «generado». Dos voces (ald, claude) con puntaje saturado ~3,6-3,7; las otras dos (davefx, sharvard) con puntajes intermedios (media -1,0/-1,2) y 2 falsas no detectadas.
- MMS: AUROC 0,994; 41/48 detectadas, 0/76 reales marcadas. Peor con davefx (6/12).
- Lectura: tropa sí generaliza a un generador que no está en las muestras, y no es solo un atajo de VoxENES/HISPASpoof, pero con n=48 de una sola familia (VITS) y las dos voces más modernas saturadas a ~3,7. Esto no prueba ausencia de contaminación en HISPASpoof/VoxENES.

### Recomendación: **necesita datos (verificación independiente) antes de adoptarlo**; no adoptar aún
1. Resultado: tropa-voice-mini pasaría el criterio actual de la interfaz en HISPASpoof y VoxENES, con IC95 inferior >= 0,96 por veredicto, sin abstención. Es una mejora enorme (AUROC 0,54-0,80 -> 0,98-1,00) y sobre un modelo permisivo (Apache-2.0).
2. Por qué no basta: (a) datos de entrenamiento no divulgados y separación casi perfecta (AUROC 1,000 en 6 generadores de HISPASpoof) es la firma típica de contaminación; (b) el control Piper (n=48) se comporta bien pero no es suficiente; (c) en el propio README de MMS/NII, otro detector de 2025 con datos documentados tiene EER 32,8% en Deepfake-Eval-2024 (audio de redes reales), es decir, estos detectores caen en contenido fuera de distribución.
3. Qué falta, en orden: (i) un conjunto fuera de las muestras con generadores recientes y reales de otra procedencia (el acceso oficial a Deepfake-Eval-2024 de audio, HABLA oficial, o clonar voces nuevas con modelos que se pueda ejecutar localmente, p. ej. Piper/XTTS/otro TTS abierto en español de 2026, con 150-300 archivos nuevos); (ii) fijar la política de abstención en esa evaluación, no en HISPASpoof/VoxENES; (iii) medir latencia por archivo largo (la corrida es de una ventana de 4 s; el autor usa ventanas de 6 s con paso de 3 s y la media del 30% superior).
4. Costo en CPU de la verificación: ~0,6 s por ventana de 4 s con 4 hilos; 300 archivos x 10 canales = ~30 min. Ajuste fino no es necesario si (i) confirma el resultado; si no lo confirma, ajustar sobre un modelo así en CPU no es viable sin GPU (300 M de parámetros): requeriría GPU alquilada unas horas.
5. Licencias: tropa (Apache-2.0) es utilizable en la herramienta pública; MMS-300M-AntiDeepfake (CC BY-NC-SA 4.0) solo para investigación; si se quiere como segundo detector, no se puede ofrecer en una herramienta de uso comercial y exigiría compartir igual lo derivado.

### Archivos tocados (nada se consignó en git)
`src/dflab/detectors_ssl.py`, `tests/test_detectors_ssl.py`, `scripts/voz_bar.py`, `scripts/control_piper.py`, `scripts/run_voz_ssl.sh`, `scripts/run_voz_cola.sh`, `models/tropa-voice-mini/`, `models/mms300m-antideepfake/`, `data/control_piper/` (48 wav), `results/{tropa-voice-mini,mms300m-antideepfake}_{,voxenes_}scores.csv`, `..._report.md`, `..._bar.md`, `results/control_piper*.{txt,csv}`, `logs/voz_*.log`, `logs/dl_voz*.log`, esta nota. `results/sample.csv` y `sample_voxenes.csv` se reescribieron con el mismo contenido (150+150 y 150+300). Suite completa: 156 pruebas pasan (`python -m pytest -q`).
