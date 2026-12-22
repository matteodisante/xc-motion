"""Figure: histogram of rho for the flights to study, one curve per terrain; the closed and the open flights are shaded.

Run from the repository folder: uv run python -m report.fig.opening
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from report.numbers.opening import BIN, study_openings
from src.opening.opening import CLOSED, OPEN
from src.terrain.terrain import TERRAINS

HERE = Path(__file__).parent
COLORS = {"flatlands": "#8cc751", "middle lands": "#1f6b35", "highlands": "#b4501a"}
YLABEL = {"": "voli (%)", "_en": "flights (%)"}  # Italian report, English translation

flights = study_openings()
edges = np.linspace(0, 1, round(1 / BIN) + 1)
for lang, ylabel in YLABEL.items():
    fig, ax = plt.subplots(figsize=(5.2, 3))
    for left, right, name in [(0, CLOSED, "closed"), (OPEN, 1, "open")]:
        ax.axvspan(left, right, color="#efefef", linewidth=0)
        ax.text((left + right) / 2, 82, name, color="#666666", ha="center", va="top", fontsize=9)
    for terrain in TERRAINS:
        rho = flights.loc[flights["terrain"] == terrain, "rho"]
        ax.stairs(100 * np.histogram(rho, edges)[0] / len(rho), edges, color=COLORS[terrain], linewidth=1.8, label=terrain)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 85)
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="center", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / f"opening{lang}.pdf")
