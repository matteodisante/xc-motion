"""Table: flights to study in each terrain class when a flight needs 50, 60, 70 or 80% of its fixes in the class,
and the median duration of the flights of each class at 80%, the threshold we use.

Run from the repository folder: uv run python -m report.tables.terrain
"""
from pathlib import Path

import numpy as np
import pandas as pd

from clean.clean import study_flights
from terrain.terrain import MIN_SHARE

HERE = Path(__file__).parent
DATA = Path("/Volumes/SSD_DATA/xc-motion")
CLASSES = ["plains", "hills", "low mountains", "high mountains"]
NAMES = ["misto", "pianura", "collina", "bassa montagna", "alta montagna"]

flights = study_flights(pd.read_parquet(DATA / "clean/flights.parquet"))
flights = flights.merge(pd.read_parquet(DATA / "terrain/flights.parquet"))
share = flights[CLASSES].to_numpy() / flights[["n_kept"]].to_numpy()
hours = flights["duration_s"].to_numpy() / 3600

cells = {k: [] for k in range(5)}
for threshold in [0.5, 0.6, 0.7, MIN_SHARE]:
    k = np.where(share.max(axis=1) >= threshold, share.argmax(axis=1) + 1, 0)  # 0 = mixed
    for c in range(5):
        n = int((k == c).sum())
        cells[c].append(f"{n:,}".replace(",", r"\,") + f" ({100 * n / len(k):.1f}\\%)")
for c in range(5):
    cells[c].append(f"{np.median(hours[k == c]):.1f} h")  # k is the one of the last threshold, 80%

lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"terreno & $50\%$ & $60\%$ & $70\%$ & $80\%$ (scelta) & durata mediana \\", r"\midrule"]
for c in [1, 2, 3, 4, 0]:
    lines.append(" & ".join([NAMES[c]] + cells[c]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "terrain_thresholds.tex").write_text("\n".join(lines) + "\n")
print(len(flights), "flights")
print("\n".join(lines))
