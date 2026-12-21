"""Table: flights to study in each terrain class when a flight needs 50, 60, 70 or 80% of its fixes in the class.
We use 80%. Writes the Italian table and its English translation (_en).

Run from the repository folder: uv run python -m report.tables.terrain
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.clean.clean import study_flights
from src.terrain.terrain import MIN_SHARE

HERE = Path(__file__).parent
DATA = Path("/Volumes/SSD_DATA/xc-motion")
CLASSES = ["plains", "hills", "low mountains", "high mountains"]
NAMES = {"": ["misto", "pianura", "collina", "bassa montagna", "alta montagna"],  # Italian report
         "_en": ["mixed", "plains", "hills", "low mountains", "high mountains"]}  # English translation
HEADER = {"": "terreno", "_en": "terrain"}
CHOSEN = {"": "scelta", "_en": "chosen"}

flights = study_flights(pd.read_parquet(DATA / "clean/flights.parquet"))
flights = flights.merge(pd.read_parquet(DATA / "terrain/flights.parquet"))
share = flights[CLASSES].to_numpy() / flights[["n_kept"]].to_numpy()

cells = {k: [] for k in range(5)}
for threshold in [0.5, 0.6, 0.7, MIN_SHARE]:
    k = np.where(share.max(axis=1) >= threshold, share.argmax(axis=1) + 1, 0)  # 0 = mixed
    for c in range(5):
        n = int((k == c).sum())
        cells[c].append(f"{n:,}".replace(",", r"\,") + f" ({100 * n / len(k):.1f}\\%)")

for lang in NAMES:
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             HEADER[lang] + r" & $50\%$ & $60\%$ & $70\%$ & $80\%$ (" + CHOSEN[lang] + r") \\", r"\midrule"]
    for c in [1, 2, 3, 4, 0]:
        lines.append(" & ".join([NAMES[lang][c]] + cells[c]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (HERE / f"terrain_thresholds{lang}.tex").write_text("\n".join(lines) + "\n")
print(len(flights), "flights")
print("\n".join(lines))
