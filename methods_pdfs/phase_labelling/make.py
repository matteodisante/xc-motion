"""What phase_labelling.tex takes from the code and the report does not already have: the two tables of the comparisons
(numbers.tex), the functions shown in the text (code/*.py) and the figure of the thresholds. The other numbers, tables and
figures of the note are those of the report (report/numbers, report/tables, report/fig).

Input: thresholds.json and compare.json, written by src/phases/thresholds.py and compare.py.

Run from the repository folder: uv run python -m methods_pdfs.phase_labelling.make
"""
import inspect
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.phases import label, thresholds, variables
from src.phases.label import PHASES
from src.phases.variables import OUT

HERE = Path(__file__).parent
ORANGE = "#EB6834"
SHOWN = (variables.turn_rate, variables.straight_count, variables.same_side_count, variables.three_variables,
         label.rule, label.majority)


def draw_thresholds(turn, circle):
    """The density of |turn| with its threshold, and the time of a full circle, on all the study flights."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.5))
    centres, density, _ = thresholds.turn_density(turn)
    left.plot(centres, turn[:thresholds.BINS] / turn.sum() / thresholds.BIN, color="#bbbbbb", lw=0.8)
    left.plot(centres, density, color="#333333", lw=1.4)
    left.axvline(thresholds.turn_threshold(turn), color=ORANGE, lw=1.2)
    left.set(xlim=(0, 0.6), ylim=(0, 4), xlabel=r"$|\theta|$ (rad/s)", ylabel="densità")
    right.bar(np.arange(len(circle)), circle / circle.sum(), width=1, color="#bbbbbb")
    right.axvline(thresholds.circle_time(circle), color=ORANGE, lw=1.2)
    right.set(xlim=(10, 60), xlabel="durata di un giro completo (s)", ylabel="frazione")
    for ax in (left, right):
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
    fig.tight_layout()
    fig.savefig(HERE / "thresholds.pdf")


def comparison_tables(compare):
    """The two tables of the appendix, from compare.json (src/phases/compare.py): the votes on all the flights, and ours
    against Vilpellet on the flights both label; then the confusion of our vote against his, in percent of his rows."""
    names = {"climb": r"\sal", "search": r"\ric", "transition": r"\tra"}

    def rows(labellings, agreements, against):
        lines = [" & ".join(["fasi all'ora"] + [f"{l['phases_per_hour']['all']:.0f}" for l in labellings]) + r" \\"]
        for phase in PHASES:
            lines.append(" & ".join([f"tempo in {names[phase]}{{}} (\\%)"] + [f"{100 * l['share'][phase]:.0f}" for l in labellings]) + r" \\")
        for phase in PHASES:
            lines.append(" & ".join([f"durata mediana di {names[phase]}{{}} (s)"] + [f"{l['median_duration_s'][phase]:.0f}" for l in labellings]) + r" \\")
        lines.append(r"\midrule")
        for key, text in (("same", f"accordo con {against} (\\%)"), ("flight_median", "per volo: mediana (\\%)"), ("flight_p10", "per volo: 10° percentile (\\%)")):
            lines.append(" & ".join([text] + ["--" if a is None else f"{100 * a[key]:.0f}" for a in agreements]) + r" \\")
        return "\n".join(lines)

    votes, ref = compare["votes"], compare["reference_vote"]
    every = compare["all_flights"]
    votes_rows = rows([every["labelling"][f"vote_{v}"] for v in votes],
                      [None if v == ref else every["agreement"][f"{v}_vs_{ref}"] for v in votes], f"voto {ref} s")
    his = compare["vilpellet"]
    his_rows = rows([his["labelling"][f"vote_{v}"] for v in votes] + [his["labelling"]["vilpellet"]],
                    [his["agreement"][str(v)] for v in votes] + [None], "Vilpellet")
    table = np.array(his["agreement"][str(ref)]["confusion_seconds"], float)
    table = 100 * table / table.sum(axis=1, keepdims=True)
    confusion = "\n".join(" & ".join([names[phase]] + [f"{p:.0f}" for p in row]) + r" \\" for phase, row in zip(PHASES, table))
    return {"cmpVotesRows": votes_rows, "cmpHisRows": his_rows, "cmpConfusion": confusion}


def main():
    found = json.loads((OUT / "thresholds.json").read_text())
    draw_thresholds(np.array(found["turn_counts"]), np.array(found["circle_counts"]))
    numbers = comparison_tables(json.loads((OUT / "compare.json").read_text()))
    lines = ["% written by make.py, do not edit"]
    lines += [rf"\newcommand{{\{name}}}{{{value}}}" for name, value in numbers.items()]
    (HERE / "numbers.tex").write_text("\n".join(lines) + "\n")
    (HERE / "code").mkdir(exist_ok=True)
    for function in SHOWN:
        (HERE / "code" / f"{function.__name__}.py").write_text(inspect.getsource(function))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
