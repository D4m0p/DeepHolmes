# DF26 (submuestra de evaluación): detectores de imagen sobre fotogramas

100 videos reales y 300 falsos; 4 fotogramas por video, promediados por video. Platt y corte 0,5 de `config/umbrales.json`, sin reajuste. Solo evaluación (licencia DF26).

| Detector | Generador | Acceso | n | AUROC vs reales | Marcados «generado» (p>=0,5) |
|---|---|---|---|---|---|
| commfor384 | real (falsos positivos) | - | 100 | - | 0.22 |
| commfor384 | Grok_Imagine | closed | 30 | 0.754 | 0.63 |
| commfor384 | HunyuanVideo_1.5_14b_i2v | open | 30 | 0.737 | 0.60 |
| commfor384 | HunyuanVideo_1.5_14b_t2v | open | 30 | 0.711 | 0.57 |
| commfor384 | Kling_3.0 | closed | 30 | 0.829 | 0.70 |
| commfor384 | LTX_2.3_distilled_i2v | open | 30 | 0.664 | 0.47 |
| commfor384 | LTX_2.3_distilled_t2v | open | 30 | 0.751 | 0.57 |
| commfor384 | Veo_3.1 | closed | 30 | 0.799 | 0.77 |
| commfor384 | Wan_2.2_14b_i2v | open | 30 | 0.572 | 0.37 |
| commfor384 | Wan_2.2_14b_t2v | open | 30 | 0.805 | 0.77 |
| commfor384 | Wan_2.6 | closed | 30 | 0.953 | 0.93 |
| commfor_frontier | real (falsos positivos) | - | 100 | - | 0.36 |
| commfor_frontier | Grok_Imagine | closed | 30 | 0.934 | 1.00 |
| commfor_frontier | HunyuanVideo_1.5_14b_i2v | open | 30 | 0.802 | 0.90 |
| commfor_frontier | HunyuanVideo_1.5_14b_t2v | open | 30 | 0.724 | 0.70 |
| commfor_frontier | Kling_3.0 | closed | 30 | 0.860 | 0.93 |
| commfor_frontier | LTX_2.3_distilled_i2v | open | 30 | 0.692 | 0.73 |
| commfor_frontier | LTX_2.3_distilled_t2v | open | 30 | 0.888 | 0.93 |
| commfor_frontier | Veo_3.1 | closed | 30 | 0.909 | 0.97 |
| commfor_frontier | Wan_2.2_14b_i2v | open | 30 | 0.691 | 0.70 |
| commfor_frontier | Wan_2.2_14b_t2v | open | 30 | 0.936 | 1.00 |
| commfor_frontier | Wan_2.6 | closed | 30 | 0.999 | 1.00 |
| combinado (app) | real (falsos positivos) | - | 100 | - | 0.24 |
| combinado (app) | Grok_Imagine | closed | 30 | 0.879 | 0.87 |
| combinado (app) | HunyuanVideo_1.5_14b_i2v | open | 30 | 0.801 | 0.77 |
| combinado (app) | HunyuanVideo_1.5_14b_t2v | open | 30 | 0.745 | 0.70 |
| combinado (app) | Kling_3.0 | closed | 30 | 0.869 | 0.93 |
| combinado (app) | LTX_2.3_distilled_i2v | open | 30 | 0.714 | 0.47 |
| combinado (app) | LTX_2.3_distilled_t2v | open | 30 | 0.859 | 0.83 |
| combinado (app) | Veo_3.1 | closed | 30 | 0.891 | 0.87 |
| combinado (app) | Wan_2.2_14b_i2v | open | 30 | 0.664 | 0.50 |
| combinado (app) | Wan_2.2_14b_t2v | open | 30 | 0.908 | 0.97 |
| combinado (app) | Wan_2.6 | closed | 30 | 0.983 | 1.00 |
| combinado (app) | TODOS open | open | 180 | 0.782 | 0.71 |
| combinado (app) | TODOS closed | closed | 120 | 0.905 | 0.92 |
