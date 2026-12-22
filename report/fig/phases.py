"""Figure: one flight cut into phases. Left, its track seen from above, coloured by the phase after the vote. Right, in
the seconds SHOWN: altitude, turn, the three yes/no answers, the phase given by the rule before the vote and after it.

Run from the repository folder: ../xc-lab/common/memguard.sh 3 uv run python -m report.fig.phases
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from report.numbers.phases import example_flight
from src.phases import compare, label, variables
from src.phases.label import PHASES
from src.phases.variables import OUT

HERE = Path(__file__).parent
SHOWN = (1700, 2700)  # s from the start of the flight
COLORS = ["#1BAF7A", "#EB6834", "#2A78D6"]  # climb, search, transition
TEXT = {"": dict(altitude="quota (m)", turn="virata\n(rad/s)", straight="dritto", rising="sale", one_way="un lato",
                 before="prima del voto", voted="dopo il voto", minutes="minuti dall'inizio del volo", east="est (km)",
                 north="nord (km)", start="inizio"),
        "_en": dict(altitude="altitude (m)", turn="turn rate\n(rad/s)", straight="straight", rising="rising",
                    one_way="one way", before="before the vote", voted="after the vote", minutes="minutes from the start of the flight",
                    east="east (km)", north="north (km)", start="start")}


def strip(ax, seconds, values, colors, name):
    """One row of the figure: a bar coloured by value."""
    first, last, value = label.runs(values)
    for a, b, v in zip(first, last, value):
        if colors[v] is not None:
            ax.axvspan(seconds[a] / 60, (seconds[b] + 1) / 60, color=colors[v], lw=0)
    ax.set_yticks([])
    ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)


def main():
    f = example_flight()
    x, y, z = f["x"], f["y"], f["z"]
    seconds = f["seconds"].astype(int) - int(f["t"][0])  # on the clock of the flight, whose second 0 is its first fix
    a, b = SHOWN
    shown = (seconds >= a) & (seconds < b)

    # the vote must be the phases written by src/phases/label.py
    saved = pd.read_parquet(OUT / "phases.parquet", filters=[("flight_id", "==", compare.EXAMPLE)])
    from_file = np.concatenate([[PHASES.index(p)] * (e - s + 1) for p, s, e in zip(saved["phase"], saved["t_start"], saved["t_end"])])
    assert saved["t_start"].iloc[0] == f["seconds"][0] and np.array_equal(from_file, f["voted"]), "vote differs from phases.parquet"

    for lang, text in TEXT.items():
        fig = plt.figure(figsize=(7, 4.6))
        grid = fig.add_gridspec(7, 2, width_ratios=[1, 1.9], height_ratios=[3, 2.4] + [0.55] * 5, hspace=0.35, wspace=0.42)

        ax = fig.add_subplot(grid[:, 0])
        runs_first, runs_last, phase = label.runs(f["voted"][shown])
        for i, j, p in zip(runs_first, runs_last, phase):
            part = slice(a + i, a + j + 2)  # the second after the run too, so that the runs touch
            ax.plot((x[part] - x[a]) / 1000, (y[part] - y[a]) / 1000, color=COLORS[p], lw=1)
        for p in range(3):
            ax.plot([], [], color=COLORS[p], lw=2.5, label=PHASES[p])
        ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, columnspacing=1, handlelength=1.2)
        ax.plot(0, 0, "o", color="#333333", ms=4)
        ax.annotate(text["start"], (0, 0), xytext=(6, -2), textcoords="offset points", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(text["east"], fontsize=8)
        ax.set_ylabel(text["north"], fontsize=8)

        s = np.arange(a, b)
        rows = [fig.add_subplot(grid[0, 1])]
        rows += [fig.add_subplot(grid[i, 1], sharex=rows[0]) for i in range(1, 7)]
        rows[0].plot(s / 60, z[a:b], color="#333333", lw=1)
        rows[0].set_ylabel(text["altitude"], fontsize=8)
        turn = variables.turn_rate(x, y)[a - variables.TURN_STEP:b - variables.TURN_STEP]
        rows[1].axhspan(-variables.TURN_MAX, variables.TURN_MAX, color="#dddddd", lw=0)
        rows[1].plot(s / 60, turn, color="#333333", lw=0.6)
        rows[1].set_ylabel(text["turn"], fontsize=8)
        for ax, shift, name in zip(rows[2:5], (4, 2, 1), (text["straight"], text["rising"], text["one_way"])):
            strip(ax, seconds[shown], f["symbols"][shown] // shift % 2, [None, "#555555"], name)
        strip(rows[5], seconds[shown], f["path"][shown], COLORS, text["before"])
        strip(rows[6], seconds[shown], f["voted"][shown], COLORS, text["voted"])
        for ax in rows[:6]:
            ax.tick_params(labelbottom=False, labelsize=7)
        for ax in rows[2:6]:
            ax.tick_params(bottom=False)
        rows[6].tick_params(labelsize=7)
        rows[6].set_xlabel(text["minutes"], fontsize=8)
        rows[0].set_xlim(a / 60, b / 60)
        fig.savefig(HERE / f"phases{lang}.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
