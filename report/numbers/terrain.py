"""Numbers of the section Terreno, written to terrain.tex as LaTeX commands. The thresholds are the constants of
src/terrain/terrain.py, the rest comes from its output; the counts of the cells are the ones printed in its run.log.

Run from the repository folder: uv run python -m report.numbers.terrain
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from src.clean.clean import OUT as CLEAN
from src.clean.clean import study_flights
from report.numbers.clean import count
from src.terrain.terrain import CELL, CLASSES, HALF, MIN_SHARE, OUT, THRESHOLDS


def main():
    log = (OUT / "run.log").read_text().splitlines()
    known = int(log[0].removeprefix("cells with an elevation "))
    cells = ast.literal_eval(log[1].removeprefix("cells per class "))
    none = known - sum(cells[c] for c in CLASSES[1:])  # they have an elevation but too little of their square has one

    flights = study_flights(pd.read_parquet(CLEAN / "flights.parquet")).merge(pd.read_parquet(OUT / "flights.parquet"))
    fixes = flights[CLASSES].to_numpy()
    is_mixed = flights["terrain"] == "mixed"
    mixed = fixes[is_mixed][:, 1:]
    two = np.sort(np.argsort(-mixed, axis=1)[:, :2], axis=1)  # the two main classes: 0 plains ... 3 high mountains

    numbers = {
        "PlainsMax": f"{THRESHOLDS[0]}",
        "HillsMax": f"{THRESHOLDS[1]}",
        "LowMax": f"{THRESHOLDS[2]}",
        "Square": f"{2 * HALF * CELL // 1000}",  # km
        "Share": f"{100 * MIN_SHARE:.0f}",
        "Cells": count(known),
        "CellsPlains": f"{100 * cells['plains'] / known:.1f}",
        "CellsHills": f"{100 * cells['hills'] / known:.1f}",
        "CellsLow": f"{100 * cells['low mountains'] / known:.1f}",
        "CellsHigh": f"{100 * cells['high mountains'] / known:.1f}",
        "CellsNone": f"{100 * none / known:.1f}",
        "FixesNone": f"{100 * fixes[:, 0].sum() / fixes.sum():.1f}",
        "Mixed": f"{100 * len(mixed) / len(flights):.0f}",
        "Pure": count(int((~is_mixed).sum())),
        "MixedHours": f"{flights.loc[is_mixed, 'duration_s'].median() / 3600:.1f}",
        "PureHours": f"{flights.loc[~is_mixed, 'duration_s'].median() / 3600:.1f}",
        "MixedHillsLow": f"{100 * np.mean((two == [1, 2]).all(axis=1)):.0f}",
        "MixedLowHigh": f"{100 * np.mean((two == [2, 3]).all(axis=1)):.0f}",
    }
    lines = ["% written by report/numbers/terrain.py, do not edit"]
    lines += [rf"\newcommand{{\terrain{name}}}{{{value}}}" for name, value in numbers.items()]
    Path(__file__).with_suffix(".tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
