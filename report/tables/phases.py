"""Tables of the section on the phases: the fixed rule, the phases of the study flights, what moving each threshold does,
the phases of the rule against those of two hidden Markov models (trained on our flights, and Vilpellet's own), and for the
appendix where the training of the first one starts and ends, and the symbols of each of its phases. Each is written in Italian and in English (_en) as a tabular for \\input.

Run from the repository folder: uv run python -m report.tables.phases
"""
import json
from pathlib import Path

import numpy as np

from report.numbers.clean import count
from report.numbers.phases import CHECKS, durations
from src.phases import label, variables
from src.phases.compare import HIS_VOTE
from src.phases.hmm import check as hmm
from src.phases.label import PHASES
from src.phases.variables import OUT

HERE = Path(__file__).parent
RULE = {"": ["dritto", "sale", "un lato", "fase", "che cosa fa il pilota", r"\% della fase"],
        "_en": ["straight", "rising", "one way", "phase", "what the pilot does", r"\% of the phase"]}
WIDE = f"{2 * np.pi / variables.TURN_MAX:.0f}"  # s, a slower circle has only weak turns
SITUATION = {"": {3: "sale in termica girando in tondo", 7: f"sale in termica con giri larghi (oltre {WIDE}~s)",
                  4: "plana dritto e scende", 6: "va dritto e sale, per esempio lungo un costone", 5: "scende con una curva larga",
                  2: "gira di qua e di là, e sale", 0: "gira di qua e di là, e scende", 1: "gira in tondo, ma senza salire"},
             "_en": {3: "climbs in a thermal by circling", 7: f"climbs in a thermal with wide circles (over {WIDE}~s)",
                     4: "glides straight and descends", 6: "flies straight and rises, e.g.\\ along a ridge",
                     5: "descends along a wide bend", 2: "turns this way and that, and rises",
                     0: "turns this way and that, and descends", 1: "circles, but without rising"}}
"""the flight situation behind each symbol, 4 * straight + 2 * rising + one way"""
RESULTS = {"": ["fase", "fasi all'ora", r"\% del tempo", "durata mediana (s)", r"10--90\% (s)"],
           "_en": ["phase", "phases per hour", r"\% of time", "median duration (s)", r"10--90\% (s)"]}
ALL = {"": "tutte", "_en": "all"}
SENSITIVITY = {"": ["soglia (in uso)", "valori provati", r"\% di secondi che cambiano", "fasi all'ora", r"\% in climb", r"\% in search"],
               "_en": ["threshold (in use)", "values tried", r"\% of seconds changed", "phases per hour", r"\% in climb", r"\% in search"]}
EMIT = {"": ["dritto", "sale", "un lato", "fase della regola"], "_en": ["straight", "rising", "one way", "phase of the rule"]}
LEARNED = {"": r"\% dei secondi della fase, nell'HMM", "_en": r"\% of the seconds of the phase, in the HMM"}
START = {"": ["fase", "dritto", "sale", "un lato"], "_en": ["phase", "straight", "rising", "one way"]}
COMPARE = {"": ["metodo", "fasi all'ora", r"\% del tempo", "durata mediana (s)", r"\% stessa fase"],
           "_en": ["method", "phases per hour", r"\% of time", "median duration (s)", r"\% same phase"]}
METHODS = {"": ["regola", "HMM riallenato", "HMM di Vilpellet"], "_en": ["rule", "retrained HMM", "Vilpellet's HMM"]}
BLOCKS = {"": [r"tutti i voli puliti, voto di {}~s per lato", r"{} voli in comune, voto di {}~s per lato"],
          "_en": [r"all the clean flights, vote of {}~s per side", r"{} common flights, vote of {}~s per side"]}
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
    compared = json.loads((OUT / "compare.json").read_text())
    every = compared["all_flights"]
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
                answers = [str(int(a)) for a in (s // 4, s // 2 % 2, s % 2)]
                rows.append(answers + [PHASES[i], SITUATION[lang][s], f"{100 * seconds[s] / seconds[of_rule == i].sum():.0f}"])
        write("rule", lang, RULE[lang], rows, columns="cccllr")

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

    emit = np.array(model["emit"])  # probability of each symbol (column) in each phase (row)
    for lang in EMIT:
        rows = []
        for i in (0, 2, 1):  # the same order as the table of the rule
            for s in sorted(np.flatnonzero(of_rule == i), key=lambda s: -seconds[s]):
                cells = [rf"\textbf{{{100 * emit[j, s]:.2f}}}" if j == i else f"{100 * emit[j, s]:.2f}" for j in (0, 2, 1)]
                rows.append([str(s // 4), str(s // 2 % 2), str(s % 2), PHASES[i], *cells])
        above = [rf" & & & & \multicolumn{{3}}{{c}}{{{LEARNED[lang]}}} \\", r"\cmidrule(l){5-7}"]
        write("hmm_emit", lang, EMIT[lang] + [PHASES[j] for j in (0, 2, 1)], rows, above, "ccclrrr")

    his = compared["vilpellet"]
    blocks = [(cmp, of_hmm, json.loads((OUT / "hmm/compare.json").read_text())["same_after_vote"]),
              (his["labelling"][f"vote_{HIS_VOTE}"], his["labelling"]["vilpellet"], his["agreement"][str(HIS_VOTE)]["same"])]
    for lang in COMPARE:
        method, per_hour, time, duration, same_word = COMPARE[lang]
        above = [rf" & & \multicolumn{{3}}{{c}}{{{time}}} & \multicolumn{{3}}{{c}}{{{duration}}} & \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}"]
        titles = [BLOCKS[lang][0].format(label.VOTE), BLOCKS[lang][1].format(count(his["common_flights"]), HIS_VOTE)]
        rows = []
        for k, (ours, other, same) in enumerate(blocks):
            rows.append([rf"\multicolumn{{9}}{{l}}{{\emph{{{titles[k]}}}}}"])
            for name, one, agree in ((METHODS[lang][0], ours, ""), (METHODS[lang][k + 1], other, f"{100 * same:.1f}")):
                rows.append([name, f"{one['phases_per_hour']['all']:.1f}", *(f"{100 * one['share'][p]:.0f}" for p in PHASES),
                             *(f"{one['median_duration_s'][p]:.0f}" for p in PHASES), agree])
        write("compare", lang, [method, per_hour, *PHASES, *PHASES, same_word], rows, above)
    for lang in ("", "_en"):
        for name in ("rule", "results", "sensitivity", "hmm_start", "hmm_emit", "compare"):
            print((HERE / f"phases_{name}{lang}.tex").read_text())


if __name__ == "__main__":
    main()
