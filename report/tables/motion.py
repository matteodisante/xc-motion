"""Table: the law of the MSD, the mean duration of the phases and the success of the search on each terrain, with their bands.
Writes the Italian table and its English translation (_en).

Run from the repository folder: uv run python -m report.tables.motion
"""
from pathlib import Path

import pandas as pd

from report.numbers.clean import count
from report.numbers.motion import load
from src.motion.msd import OUT
from src.terrain.terrain import TERRAINS

HERE = Path(__file__).parent
WORDS = {"": ["voli", r"distanza in un'ora (km)", "durata media di {} (s)", r"search seguite da climb (\%)"],  # Italian report
         "_en": ["flights", "distance in one hour (km)", "mean duration of {} (s)", r"searches followed by a climb (\%)"]}


def cell(value, digits):
    """A value and its band."""
    v, low, high = (f"{x:.{digits}f}" for x in value)
    return f"{v} ({low}--{high})"


laws, phases = load("msd"), load("survival")
number = pd.read_parquet(OUT / "msd_flights.parquet", columns=["terrain"])["terrain"].value_counts()
for lang, (flights, hour, duration, success) in WORDS.items():
    rows = [[flights, *(count(int(number[t])) for t in TERRAINS)]]
    for name, key, digits in [(r"$\bar\alpha$", "alpha_bar", 3), (r"$\bar K$ (m$^2$/s$^{\bar\alpha}$)", "k_bar", 0), (hour, "hour", 1)]:
        rows.append([name, *(cell(laws[t]["chained"][key], digits) for t in TERRAINS)])
    for phase in ["climb", "search", "transition"]:
        rows.append([duration.format(phase), *(cell(phases[t][phase]["mean"], 0) for t in TERRAINS)])
    rows.append([success, *(cell(phases[t]["success"], 1) for t in TERRAINS)])
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", " & ".join(["", *TERRAINS]) + r" \\", r"\midrule"]
    for i, row in enumerate(rows):
        lines += [r"\midrule"] * (i in (1, 4)) + [" & ".join(row) + r" \\"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (HERE / f"motion{lang}.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
