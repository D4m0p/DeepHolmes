---
title: DeepHolmes
emoji: 🔎
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
license: apache-2.0
short_description: Detector de imágenes y voces generadas por IA que dice cuándo no se puede saber
---

# DeepHolmes

DeepHolmes es una interfaz web que estima si una imagen o un audio con voz
fue generado por inteligencia artificial. En imágenes, si los dos detectores no
coinciden, responde **"No se puede saber"** en lugar de forzar una respuesta.

## Qué es y qué no es

- Es un indicio estadístico, no una prueba. Un resultado "Parece real" no
  garantiza autenticidad, y uno "Parece generado" no garantiza lo contrario.
- Los detectores pierden precisión con imágenes recomprimidas, reducidas o
  capturadas de pantalla, y con generadores posteriores a su entrenamiento.
- La voz es experimental: un solo detector (tropa-voice-mini, Apache-2.0),
  validado con audios de lectura y voces de dos programas de código abierto,
  no con clonación de voz moderna ni con audios de redes. Analiza solo los
  primeros 4 segundos.
- Consulte las páginas "Cómo funciona" y "Límites" de la propia aplicación.

## Privacidad (resumen)

- Los archivos se analizan en memoria o en un directorio temporal y se descartan
  al terminar; no se guardan ni se usan para entrenar.
- No hay cuentas ni cookies de seguimiento. Para limitar el abuso se usa un cupo
  por dirección IP, que se conserva solo en memoria.
- La única petición a terceros desde la página es la carga de tipografías de
  Google Fonts.
- Detalle completo en la página "Privacidad" de la aplicación.

## Licencias y créditos

- **CommFor-384**: Community Forensics (Park y Owens, CVPR 2025), pesos oficiales
  `OwensLab/commfor-model-384`, licencia MIT.
- **CommFor Frontier**: ajuste independiente (no oficial)
  `Thermostatic/community-forensics-frontier-detector-2026-08`, licencia MIT.
- **Plantilla visual**: Kedhareswer Naidu, licencia MIT, "Copyright (c) 2026 Kedhareswer Naidu".
- Código de DeepHolmes: Copyright 2026 D4m0p, licencia Apache-2.0 (ver LICENSE y NOTICE).
