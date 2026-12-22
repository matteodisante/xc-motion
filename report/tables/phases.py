"""Tables of the section on the phases: the fixed rule, the phases of the study flights, what moving each threshold does,
and for the appendix on the hidden Markov model where its training starts and ends, and its phases against those of the
rule. Each is written in Italian and in English (_en) as a tabular for \\input.

Run from the repository folder: uv run python -m report.tables.phases
"""
import json
from pathlib import Path

import numpy as np

from report.numbers.phases import CHECKS, durations
from src.phases import label, variables
from src.phases.hmm import check as hmm
from src.phases.label import PHASES
from src.phases.variables import OUT

HERE = Path(__file__).parent
RULE = {"": ["dritto", "sale", "un lato", "fase", r"\% della fase"],
        "_en": ["straight", "rising", "one way", "phase", r"\% of the phase"]}
YES = {"": ("no", "sì"), "_en": ("no", "yes")}
RESULTS = {"": ["fase", "fasi all'ora", r"\% del tempo", "durata mediana (s)", r"10--90\% (s)"],
           "_en": ["phase", "phases per hour", r"\% of time", "median duration (s)", r"10--90\% (s)"]}
ALL = {"": "tutte", "_en": "all"}
SENSITIVITY = {"": ["soglia (in uso)", "valori provati", r"\% di secondi che cambiano", "fasi all'ora", r"\% in climb", r"\% in search"],
               "_en": ["threshold (in use)", "values tried", r"\% of seconds changed", "phases per hour", r"\% in climb", r"\% in search"]}
START = {"": ["fase", "dritto", "sale", "un lato"], "_en": ["phase", "straight", "rising", "one way"]}
HMM = {"": ["fase", "fasi all'ora", r"\% del tempo", "durata mediana (s)", "regola"],
       "_en": ["phase", "phases per hour", r"\% of time", "median duration (s)", "rule"]}
IN_USE = {"": "in uso", "_en": "in use"}
# name of each moved threshold with its value in use ({}), and how its tried values are written
THRESHOLDS = {
    "TURN_MAX": ({"": r"$\theta^*$ virata debole ({})", "_en": r"$\theta^*$ weak turn ({})"}, variables.TURN_MAX, lambda v: f"{v}"),
    "WINDOW": ({"": "finestra ({}~s)", "_en": "window ({}~s)"}, variables.WINDOW, lambda v: f"{v}"),
    "STRAIGHT_SHARE": ({"": r"soglia di \guillemotleft dritto\guillemotright{{}} ({}\%)", "_en": r"threshold of ``straight'' ({}\%)"},
                       f"{100 * variables.STRAIGHT_SHARE:.0f}", lambda v: f"{100 * v:.0f}"),
    "ONE_WAY_SHARE": ({"": r"soglia di \guillemotleft un lato\guillemotright{{}} ({}\%)", "_en": r"threshold of ``one way'' ({}\%)"},
                      f"{100 * variables.ONE_WAY_SHARE:.0f}", lambda v: f"{100 * v:.0f}"),
    "STRONGEST": ({"": "virate più forti ({})", "_en": "strongest turns ({})"}, variables.STRONGEST, lambda v: f"{v}"),
    "TURN_STEP": ({"": "passo della virata ({}~s)", "_en": "turn step ({}~s)"}, variables.TURN_STEP, lambda v: f"{v}"),
    "VOTE": ({"": "voto ({}~s per lato)", "_en": "vote ({}~s per side)"}, label.VOTE, lambda v: f"{v}"),
}


def write(name, lang, header, rows, above=(), columns=None):
    """above: lines to put over the header."""
    columns = columns or "l" + "r" * (len(header) - 1)
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *above, " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (HERE / f"phases_{name}{lang}.tex").write_text("\n".join(lines) + "\n")


def main():
    model = json.loads((OUT / "hmm/model.json").read_text())
    of_hmm = json.loads((OUT / "hmm/compare.json").read_text())["labelling"]
    every = json.loads((OUT / "compare.json").read_text())["all_flights"]
    cmp = every["labelling"][f"vote_{label.VOTE}"]
    runs = durations()
    inside = runs[runs["inside"]]
    checks = json.loads(CHECKS.read_text())
    tried, in_use = checks["moved"], checks["in_use"]

    seconds, of_rule = np.array(every["symbol_seconds"]), label.rule(np.arange(8))
    for lang in RULE:
        rows = []
        for i in (0, 2, 1):  # climb, transition, search: the order of the rule
            for s in sorted(np.flatnonzero(of_rule == i), key=lambda s: -seconds[s]):
                answers = [YES[lang][int(a)] for a in (s // 4, s // 2 % 2, s % 2)]
                rows.append(answers + [PHASES[i], f"{100 * seconds[s] / seconds[of_rule == i].sum():.0f}"])
        write("rule", lang, RULE[lang], rows, columns="ccclr")

    for lang in RESULTS:
        rows = []
        for phase in PHASES + [None]:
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
        rows = [[IN_USE[lang], "--", "--", f"{in_use['per_hour']:.0f}", *(f"{share:.0f}" for share in in_use["share"][:2])]]
        for key, (names, value, show) in THRESHOLDS.items():
            m = [t for t in tried if t["threshold"] == key]
            cells = [[show(t["value"]) for t in m], [f"{t['changed']:.1f}" for t in m],
                     [f"{t['per_hour']:.0f}" for t in m], [f"{t['share'][0]:.0f}" for t in m],
                     [f"{t['share'][1]:.0f}" for t in m]]
            rows.append([names[lang].format(value)] + [" / ".join(c) for c in cells])
        write("sensitivity", lang, SENSITIVITY[lang], rows)

    learned = hmm.yes_shares(np.array(model["emit"]))  # the probability of a yes to each question, after the training
    for lang in START:
        rows = [[phase] + [rf"{a:.2f} $\to$ {b:.2f}" for a, b in zip(hmm.ANSWERS[i], learned[i])]
                for i, phase in enumerate(PHASES)]
        write("hmm_start", lang, START[lang], rows)

    for lang in HMM:
        phase_word, *quantities, rule_word = HMM[lang]
        above = [" & ".join([""] + [rf"\multicolumn{{2}}{{c}}{{{q}}}" for q in quantities]) + r" \\",
                 r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"]
        rows = []
        for phase in PHASES:
            pairs = [(one["phases_per_hour"][phase], 100 * one["share"][phase], one["median_duration_s"][phase]) for one in (cmp, of_hmm)]
            rows.append([phase] + [f"{value:.{d}f}" for values, d in zip(zip(*pairs), (2, 2, 0)) for value in values])
        write("hmm", lang, [phase_word] + [rule_word, "HMM"] * 3, rows, above)
    for lang in ("", "_en"):
        for name in ("rule", "results", "sensitivity", "hmm_start", "hmm"):
            print((HERE / f"phases_{name}{lang}.tex").read_text())


if __name__ == "__main__":
    main()
