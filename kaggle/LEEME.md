# Notebooks de Kaggle (GPU)

Tres notebooks independientes. Cada uno baja sus datos, crea sus entornos, corre en la GPU y deja solo resultados (CSV y un informe en Markdown) en *Output*. No se sube nada desde la laptop: el código de DeepHolmes se clona del repositorio público en una versión fija (`57b9d45`), y los pesos y los datos se bajan de sus fuentes oficiales con revisiones fijas.

| Notebook | Qué hace | Tiempo estimado (T4 x2) | Salida |
|---|---|---|---|
| `01_audio.ipynb` | MLS español (50 hablantes) → 250 clones F5-TTS + 250 XTTS-v2 + 250 reales → detector de voz en 4 canales | 1 h 15 – 1 h 30 | `resultados_audio/` |
| `02_imagen.ipynb` | CommunityForensics-Eval (100 por grupo) + generadores de 2025 (150 c/u) → 2 detectores × 10 canales | 1 h 15 – 1 h 45 | `resultados_imagen/` |
| `03_video.ipynb` | DF26 completo (2.691 videos) → 16 fotogramas por video, limpio y recomprimido tipo WhatsApp | 1 h 30 – 2 h | `resultados_video/` |

Los tiempos son estimaciones: se probó todo en la laptop con la CPU y pocas muestras, no en Kaggle. Juntos usan unas 4–5 h de las 30 h semanales de GPU.

## Qué configurar en Kaggle (una vez)

1. **Cuenta verificada con teléfono** (Settings → Phone verification): sin eso no hay GPU ni internet en los notebooks.
2. **Secreto `HF_TOKEN`**: en un notebook, *Add-ons → Secrets → Add Secret*, nombre `HF_TOKEN`, valor = un token de lectura de huggingface.co/settings/tokens de la cuenta **D4m0p**, la que aceptó los términos de DF26. Es obligatorio para video y opcional para audio e imagen (acelera las descargas). Hay que activarlo en cada notebook (casilla junto al secreto).

## Cómo correr cada notebook

1. kaggle.com → *Code* → *New Notebook* → *File → Import Notebook* → elegir el `.ipynb`.
2. Panel derecho: *Accelerator → GPU T4 x2*, *Internet → On*, *Secrets → HF_TOKEN* activado.
3. *Save Version* → **Save & Run All (Commit)**. Corre sin tener la pestaña abierta; al terminar, los resultados quedan en la pestaña *Output* de esa versión.
4. Dejar el notebook **privado** (por las licencias: DF26 prohíbe redistribuir; XTTS-v2 y F5-TTS son de uso no comercial).

Los parámetros (cantidad de hablantes, imágenes por grupo, fotogramas, canales) están en la segunda celda de cada notebook.

## Qué trae cada salida

- **Audio:** `audio_informe.md` (marcados «generado» por canal y por modelo con IC95, AUROC, falsos positivos en reales, desglose test/dev/train), puntajes por ventana y por archivo, y `audios_flac.zip` con referencias, reales y clones (desactivable con `GUARDAR_CLIPS = False`).
- **Imagen:** los 4 informes `img_<detector>_<conjunto>_report.md` (mismas tablas que en local), `imagen_app_informe.md` (veredicto completo de la app con «duda»), puntajes y muestras.
- **Video:** `video_informe.md` (falsos positivos en reales por escenario, detección por generador, formas de agregar fotogramas, umbral reajustado solo con reales y generadores abiertos) y puntajes por fotograma y por video. Ningún video ni fotograma.

## Mantenimiento

Las fuentes están en `fuentes/` (formato *percent*) y los `.ipynb` se generan con `python kaggle/construir.py`. Para probar los scripts en la laptop: `python kaggle/construir.py --scripts DIR` los extrae, y se corren con las variables `DH_*` y `DH_DISPOSITIVO=cpu`.
Las versiones de las librerías (`requisitos/`) son las de los entornos locales al 2026-12-10, con torch para CUDA 12.6.
