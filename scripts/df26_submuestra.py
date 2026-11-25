"""Submuestra estratificada de DF26 (solo evaluación; ver LICENSE.md del conjunto).

Elige N_FAKE videos por generador y N_REAL reales, repartidos por escenario, con
semilla fija; escribe data/df26/muestra.csv y descarga solo esos videos.
data/ está fuera de git: DF26 no se puede redistribuir.
"""
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download

R = Path(__file__).resolve().parents[1]
D = R / "data" / "df26"
N_FAKE, N_REAL, SEED = 30, 100, 0


def _por_escenario(g: pd.DataFrame, n: int) -> pd.DataFrame:
    parte = n // g.scenario.nunique() + 1
    s = pd.concat([x.sample(min(len(x), parte), random_state=SEED)
                   for _, x in g.groupby("scenario")])
    return s.sample(min(len(s), n), random_state=SEED)


def main() -> None:
    v = pd.read_csv(D / "metadata" / "videos.csv")
    partes = [_por_escenario(g, N_REAL if gen == "real" else N_FAKE)
              for gen, g in v.groupby("generator")]
    m = pd.concat(partes, ignore_index=True)[
        ["video_path", "clip_id", "label", "scenario", "generator", "generator_access",
         "generator_family", "paired_real_path", "file_size_bytes"]]
    m.to_csv(D / "muestra.csv", index=False)
    print(m.groupby("generator").size().to_string())
    print(f"{len(m)} videos, {m.file_size_bytes.sum() / 1e6:.0f} MB")
    snapshot_download("DF26/DF26", repo_type="dataset", local_dir=D,
                      allow_patterns=list(m.video_path))


if __name__ == "__main__":
    main()
