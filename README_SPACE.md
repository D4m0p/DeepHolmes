---
title: DeepHolmes
emoji: 🔎
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
license: mit
short_description: Detector de imágenes generadas por IA, con abstención
---

# DeepHolmes

DeepHolmes es una interfaz web que estima si una imagen fue generada por
inteligencia artificial. Si la evidencia no alcanza para decidir, **se abstiene**
y lo dice, en lugar de forzar una respuesta.

## Qué es y qué no es

- Es un indicio estadístico, no una prueba. Un resultado "probablemente real" no
  garantiza autenticidad, y uno "probablemente generada" no garantiza lo contrario.
- Los detectores pierden precisión con imágenes recomprimidas, reducidas o
  capturadas de pantalla, y con generadores posteriores a su entrenamiento.
- Hoy solo se analizan imágenes; la pista de voz está desactivada porque sus
  umbrales aún no cumplen el criterio de abstención calibrada.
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
- **Plantilla visual**: Kedhareswer, licencia MIT.
- El código de DeepHolmes se distribuye bajo licencia MIT.
