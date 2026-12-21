"""Tables of the section Fasi del volo: what the eight symbols mean, the phases of the study flights, and what moving each
threshold does, and where the training starts and what it learns. Each is written in Italian and in English (_en) as a tabular for \\input.

Run from the repository folder: uv run python -m report.tables.phases
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from report.numbers.phases import NOTE, checks_baseline
from src.phases import label, train, variables

HERE = Path(__file__).parent
PHASE_NAMES = train.PHASES  # in English in both languages
SYMBOLS = {"": ["$s$", "dritto", "sale", "un lato", "fase", r"\% della fase"],
           "_en": ["$s$", "straight", "rising", "one way", "phase", r"\% of the phase"]}
RESULTS = {"": ["fase", "fasi all'ora", r"\% del tempo", "durata mediana (s)", r"10--90\% (s)"],
           "_en": ["phase", "phases per hour", r"\% of time", "median duration (s)", r"10--90\% (s)"]}
ALL = {"": "tutte", "_en": "all"}
SENSITIVITY = {"": ["soglia (in uso)", "valori provati", r"\% di secondi che cambiano", "fasi all'ora", r"\% in climb", r"\% in search"],
               "_en": ["threshold (in use)", "values tried", r"\% of seconds that change", "phases per hour", r"\% in climb", r"\% in search"]}
START = {"": ["fase", "dritto", "sale", "un lato"], "_en": ["phase", "straight", "rising", "one way"]}
IN_USE = {"": "in uso", "_en": "in use"}
# name of each moved threshold with its value in use ({}), and how its tried values are written
THRESHOLDS = {
    "TURN_MAX": ({"": r"$\theta^*$ virata debole ({})", "_en": r"$\theta^*$ weak turn ({})"}, variables.TURN_MAX, lambda v: f"{v}"),
    "WINDOW": ({"": "finestra ({}~s)", "_en": "window ({}~s)"}, variables.WINDOW, lambda v: f"{v}"),
    "SHARE": ({"": r"quota di accordo ({}\%)", "_en": r"agreement share ({}\%)"}, f"{100 * variables.SHARE:.0f}", lambda v: f"{100 * v:.0f}"),
    "STRONGEST": ({"": "virate più forti ({})", "_en": "strongest turns ({})"}, variables.STRONGEST, lambda v: f"{v}"),
    "TURN_STEP": ({"": "passo della virata ({}~s)", "_en": "turn step ({}~s)"}, variables.TURN_STEP, lambda v: f"{v}"),
    "VOTE": ({"": "voto ({}~s per lato)", "_en": "vote ({}~s per side)"}, label.VOTE, lambda v: f"{v}"),
}


def write(name, lang, header, rows):
    lines = [r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (HERE / f"phases_{name}{lang}.tex").write_text("\n".join(lines) + "\n")


def durations():
    """Duration (s) of every phase of the study flights except the first and the last of each flight (they are cut by
    the ends of the flight), as src/phases/compare.py does: columns phase and duration."""
    runs = pd.read_parquet(train.OUT / "phases.parquet", columns=["flight_id", "phase", "t_start", "t_end"])
    runs["phase"] = runs["phase"].astype("category")
    runs["duration"] = runs["t_end"] - runs["t_start"] + 1
    by_flight = runs.groupby("flight_id", sort=False)
    inside = (by_flight.cumcount() > 0) & (by_flight.cumcount(ascending=False) > 0)
    return runs.loc[inside, ["phase", "duration"]]


def main():
    model = json.loads((train.OUT / "model.json").read_text())
    emit = np.array(model["emit"])
    cmp = json.loads((train.OUT / "compare.json").read_text())["all_flights"]["labelling"][f"vote_{label.VOTE}"]
    inside = durations()
    tried = json.load(open(NOTE / "checks.json"))["moved"]
    _, per_hour, climb, search, _ = checks_baseline()

    for lang in SYMBOLS:
        rows = []
        for s in range(8):
            phase = int(emit[:, s].argmax())
            rows.append([str(s), str(s // 4), str(s // 2 % 2), str(s % 2), PHASE_NAMES[phase], f"{100 * emit[phase, s]:.0f}"])
        write("symbols", lang, SYMBOLS[lang], rows)

    for lang in RESULTS:
        rows = []
        for phase in PHASE_NAMES + [None]:
            d = inside["duration"] if phase is None else inside.loc[inside["phase"] == phase, "duration"]
            low, median, high = d.quantile([0.1, 0.5, 0.9])
            if phase is None:
                cells = [ALL[lang], f"{cmp['phases_per_hour']['all']:.0f}", "100"]
            else:
                cells = [phase, f"{cmp['phases_per_hour'][phase]:.0f}", f"{100 * cmp['share'][phase]:.0f}"]
                assert median == cmp["median_duration_s"][phase], (phase, median)  # the same medians as compare.json
            rows.append(cells + [f"{median:.0f}", f"{low:.0f}--{high:.0f}"])
        write("results", lang, RESULTS[lang], rows)

    for lang in SENSITIVITY:
        rows = [[IN_USE[lang], "--", "--", f"{per_hour:.0f}", f"{climb:.0f}", f"{search:.0f}"]]
        for key, (names, in_use, show) in THRESHOLDS.items():
            m = [t for t in tried if t["threshold"] == key]
            cells = [[show(t["value"]) for t in m], [f"{t['changed']:.1f}" for t in m],
                     [f"{t['per_hour']:.0f}" for t in m], [f"{t['share'][0]:.0f}" for t in m],
                     [f"{t['share'][1]:.0f}" for t in m]]
            rows.append([names[lang].format(in_use)] + [" / ".join(c) for c in cells])
        write("sensitivity", lang, SENSITIVITY[lang], rows)

    learned = train.yes_shares(emit)  # the probability of a yes to each variable, in each phase, after the training
    for lang in START:
        rows = [[phase] + [rf"{a:.2f} $\to$ {b:.2f}" for a, b in zip(train.ANSWERS[i], learned[i])]
                for i, phase in enumerate(PHASE_NAMES)]
        write("start", lang, START[lang], rows)
    print(len(inside), "phases inside")
    for lang in ("", "_en"):
        for name in ("symbols", "results", "sensitivity", "start"):
            print((HERE / f"phases_{name}{lang}.tex").read_text())


if __name__ == "__main__":
    main()
