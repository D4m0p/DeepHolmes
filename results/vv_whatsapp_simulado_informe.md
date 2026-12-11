# Canal de WhatsApp simulado (Opus mono 48 kHz, voip, ~18,5 kbps) por el analizador de la app

Cada audio normalizado se codificó en local a Ogg/Opus como una nota de voz de WhatsApp (parámetros medidos en 7 notas reales) y el .ogg pasó por `Analizador.analizar`, igual que una subida a la web. No se usó la aplicación de WhatsApp. Regla de la app sin reajuste.

| Grupo | Audios | «generado» | «real» | «duda» | p media | p mín | p máx |
|---|---|---|---|---|---|---|---|
| fake_clon | 60 | 60 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| fake_kokoro | 150 | 150 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| fake_mms | 60 | 60 | 0 | 0 | 1.000 | 0.994 | 1.000 |
| fake_vc | 60 | 60 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| real_fleurs | 84 | 1 | 83 | 0 | 0.044 | 0.004 | 0.599 |
| real_mls | 70 | 1 | 69 | 0 | 0.045 | 0.005 | 0.622 |
| fake_f5 | 24 | 24 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| fake_xtts | 60 | 60 | 0 | 0 | 1.000 | 1.000 | 1.000 |

Reales marcados «generado» (falsos positivos): 2 de 154. Sintéticos que pasan por «real»: 0 de 414. «duda»: 0. Tiempo medio por archivo: 3.3 s.

Límites: canal simulado, no el de la aplicación real (que además puede aplicar su propio procesamiento de micrófono); los falsos son de generadores ya vistos o de su familia; las 7 notas reales de WhatsApp se midieron aparte (7/7 «real»).
