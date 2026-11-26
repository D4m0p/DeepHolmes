# DeepHolmes

Detector de deepfakes de voz e imagen, pensado para el canal real: audios y fotos
que llegan por WhatsApp, llamadas o redes, ya recomprimidos. Su regla central es
que **puede abstenerse**: si la evidencia no alcanza, responde «No se puede saber»
en lugar de forzar una respuesta.

Es una ayuda, no una prueba. Nunca dice «es falso» o «es auténtico»: dice «parece».

## Qué hay

- `src/dflab/app/`: servidor web (FastAPI), analizador, calibración y textos.
- `web/app/`: interfaz pública en español (inicio, cómo funciona, límites, privacidad).
- `src/dflab/`: detectores, canales de degradación y evaluación (voz e imagen).
- `config/umbrales.json`: calibración (Platt) y umbrales de cada pista.
- `scripts/`: evaluaciones, verificación independiente de voz y de video (DF26).
- `results/`: informes y puntajes agregados de las evaluaciones.
- `Dockerfile`, `README_SPACE.md`, `docs/despliegue.md`: empaquetado para un Space de Hugging Face.

## Estado de cada pista

| Pista | Detectores | Estado |
|---|---|---|
| Imagen | CommunityForensics-384 y un ajuste independiente de 2026 | Veredicto activo; abstención cuando discrepan o la evidencia es débil. |
| Voz | tropa-voice-mini (Apache-2.0) | Experimental. Validada con audios de lectura y dos TTS de código abierto, incluso con compresión de llamadas. Con OpenVoice v2 (clonación y conversión de voz humana real) marcó 120 de 120 clones; ver `results/vv_clon_informe.md`. **No** probada con audio real de redes. Solo analiza los primeros 4 segundos. |
| Video | (ninguno) | Sin veredicto. Con DF26, los detectores de imagen sobre fotogramas dieron 24 % de falsos positivos en reales: no alcanzan. Ver `results/df26_informe.md`. |

## Ejecutar

Requiere Python 3.12+, y los pesos en `models/` (no se incluyen en el repositorio:
`commfor-384`, `commfor-frontier-2026-08` y `tropa-voice-mini`).

```
pip install -e .
PYTHONPATH=src python -m dflab.app.servidor      # http://localhost:7860
python -m pytest -q -m "not lento"
```

## Evaluación y datos

Los conjuntos de datos no se redistribuyen aquí. Deepfake-Eval-2024 y DF26 se usan
solo para evaluación: no se entrena, calibra ni fijan umbrales con ellos. La
calibración sale de otros conjuntos y de una verificación independiente propia.

## Créditos y licencias de terceros

- tropa-voice-mini, de wasitaigenerated.com, licencia Apache-2.0.
- CommunityForensics (código y pesos oficiales), licencia MIT, y su ajuste de 2026 (MIT).
- Plantilla visual de Kedhareswer Naidu, licencia MIT.

## Licencia

El código de este repositorio se distribuye bajo la licencia Apache 2.0 (ver `LICENSE`). Los pesos de los modelos y los conjuntos de datos de terceros conservan sus propias licencias, indicadas arriba.
