"""Everything in phase_labelling.tex that comes from the code: the constants and the results of the two examples
(numbers.tex), the functions shown in the text (code/*.py) and the figures. So the text says what the code does.
The thresholds found in the data come from thresholds.json, written by src/phases/thresholds.py on the external disk, the final
model and its training from model.json (src/phases/train.py), the comparisons of the appendix from compare.json
(src/phases/compare.py), and the checks on many flights from checks.json, written by checks.py.

The real flight is the one saved by the November work in xc-lab, with the phases of Vilpellet's own model.

Run from the repository folder: uv run python -m methods_pdfs.phase_labelling.make
"""
import inspect
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.clean.clean import OUT as CLEAN
from src.clean.clean import study_flights
from src.phases import hmm, label, thresholds, train, variables

HERE = Path(__file__).parent
EXAMPLE = HERE / "../../../xc-lab/methods/phase-labelling/out/example.npz"
SHOWN = (1700, 2700)  # s, the part of the flight in the figure
COLORS = ["#1BAF7A", "#EB6834", "#2A78D6"]  # climb, search, transition
VILPELLET_VOTE = 45  # s on each side, the vote of Vilpellet's code: the check that our code reproduces his uses his parameters

# The small example: two phases (climb, transition), two symbols (0 = goes down, 1 = goes up).
TOY_SYMBOLS = np.array([1, 1, 0, 1, 1, 0, 0, 0], np.uint8)
TOY_START = np.array([0.5, 0.5])
TOY_MOVE = np.array([[0.9, 0.1], [0.1, 0.9]])
TOY_EMIT = np.array([[0.1, 0.9], [0.8, 0.2]])


def example_flight():
    """The flight as cleaned fixes (whole metres and seconds), and Vilpellet's phase at each second."""
    saved = np.load(EXAMPLE)
    x, y, z = np.round(saved["xyz"])
    return pd.DataFrame({"t": saved["t"] - saved["t"][0], "x": x, "y": y, "z": z}), saved["native"]


def toy_numbers():
    ahead, scale = hmm.forward(TOY_SYMBOLS, TOY_START, TOY_MOVE, TOY_EMIT)
    p_climb = (ahead * hmm.backward(TOY_SYMBOLS, scale, TOY_MOVE, TOY_EMIT))[:, 0]
    path = hmm.best_path(TOY_SYMBOLS, TOY_START, TOY_MOVE, TOY_EMIT)
    *counts, _ = hmm.expected_counts(TOY_SYMBOLS, TOY_START, TOY_MOVE, TOY_EMIT)
    _, move, emit = hmm.new_model(*counts)
    stay = TOY_MOVE[0, 0] * TOY_EMIT[0, 0] * TOY_MOVE[0, 0]
    leave = TOY_MOVE[0, 1] * TOY_EMIT[1, 0] * TOY_MOVE[1, 0]
    return {
        "toyProb": " & ".join(f"{p:.2f}" for p in p_climb),
        "toyPath": " & ".join("CT"[i] for i in path),
        "toyStay": f"{stay:.3f}", "toyLeave": f"{leave:.3f}", "toyRatio": f"{stay / leave:.0f}",
        "toySeconds": f"{p_climb.sum():.2f}", "toyUp": f"{p_climb[TOY_SYMBOLS == 1].sum():.2f}",
        "toyEmitNew": f"{emit[0, 1]:.2f}", "toyGlideNew": f"{emit[1, 1]:.2f}",
        "toyMoveNew": f"{move[0, 0]:.2f}",
    }


def phases_of(flight, model):
    """Label the flight with the final model: the seconds with a phase, symbols, Viterbi path, voted path."""
    seconds, symbols = variables.flight_symbols(*(flight[c].to_numpy() for c in ["t", "x", "y", "z"]))
    path = hmm.best_path(symbols, *model)
    return seconds.astype(int), symbols, path, label.majority(path)


def draw_thresholds(counts):
    """The density of |turn| with its threshold, and the time of a full circle, on all the study flights."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.5))
    centres, density, _ = thresholds.turn_density(counts[0])
    left.plot(centres, counts[0][:thresholds.BINS] / counts[0].sum() / thresholds.BIN, color="#bbbbbb", lw=0.8)
    left.plot(centres, density, color="#333333", lw=1.4)
    left.axvline(thresholds.turn_threshold(counts[0]), color=COLORS[1], lw=1.2)
    left.set(xlim=(0, 0.6), ylim=(0, 4), xlabel=r"$|\theta|$ (rad/s)", ylabel="densità")
    right.bar(np.arange(len(counts[1])), counts[1] / counts[1].sum(), width=1, color="#bbbbbb")
    right.axvline(thresholds.circle_time(counts[1]), color=COLORS[1], lw=1.2)
    right.set(xlim=(10, 60), xlabel="durata di un giro completo (s)", ylabel="frazione")
    for ax in (left, right):
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
    fig.tight_layout()
    fig.savefig(HERE / "thresholds.pdf")


def threshold_numbers(counts):
    """What src/phases/thresholds.py finds on all the study flights."""
    straight, same_side = (100 * c / c.sum() for c in counts[2:])
    half = variables.STRONGEST // 2 + 1  # the more frequent side has at least this many turns
    found = {}
    for name, smooth in (("foundTurnLow", 0.01), ("foundTurnHigh", 0.05), ("foundTurn", thresholds.SMOOTH)):
        thresholds.SMOOTH = smooth  # the last one is the value in use
        found[name] = f"{thresholds.turn_threshold(counts[0]):.2f}"
    return {**found, "foundSmooth": thresholds.SMOOTH, "foundCircle": thresholds.circle_time(counts[1]),
            "shareAll": f"{straight[-1]:.0f}", "shareStep": f"{np.max(straight[variables.WINDOW // 2:-1]):.1f}",
            "sideMin": half + int(np.argmin(same_side[half:]))}


def moved_rows(moved):
    """What checks.py found moving each threshold: the values tried, then for each one the percent of the seconds that
    change phase, the phases per hour and the percent of the time in search, as the cells of a table."""
    rows = {}
    for name in dict.fromkeys(m["threshold"] for m in moved):
        tried = [m for m in moved if m["threshold"] == name]
        cells = [[f"{m['value']}" for m in tried], [f"{m['changed']:.1f}" for m in tried],
                 [f"{m['per_hour']:.0f}" for m in tried], [f"{m['share'][1]:.0f}" for m in tried]]
        rows["move" + name.replace("_", "").capitalize()] = " & ".join(" / ".join(c) for c in cells)
    paper = next(m for m in moved if m["threshold"] == "STRONGEST" and m["value"] == variables.WINDOW)
    return {**rows, "moveMost": f"{max(m['changed'] for m in moved):.0f}", "paperChanged": f"{paper['changed']:.1f}", "paperClimb": f"{paper['share'][0]:.0f}",
            "paperSearch": f"{paper['share'][1]:.0f}", "paperSearchRate": f"{paper['search_rate']:+.1f}"}


def missing_seconds():
    """Percent of the study flights with no missing second, and percent of their seconds that are missing."""
    study = study_flights(pd.read_parquet(CLEAN / "flights.parquet"))
    return {"missNone": f"{100 * np.mean(study['max_gap'] <= 1):.0f}",
            "missAll": f"{100 * (1 - (study['n_kept'] - 1).sum() / study['duration_s'].sum()):.1f}"}


def learned_tables(record):
    """The final model of src/phases/train.py (model.json), as rows of LaTeX tables: emit and move in percent, mean
    durations in s, start in percent; then the flights and the rounds of the training."""
    start, move, emit = (np.array(record[name]) for name in ("start", "move", "emit"))
    rows = []
    for symbol in range(8):
        variables_ = [str(symbol // 4), str(symbol // 2 % 2), str(symbol % 2)]
        rows.append(" & ".join([str(symbol), *variables_, *(f"{100 * p:.0f}" for p in emit[:, symbol])]) + r" \\")
    moves = [" & ".join(f"{100 * p:.1f}" for p in row) for row in move]
    stay = [f"{1 / (1 - move[i, i]):.0f}" for i in range(3)]
    return {"learnedEmit": "".join(rows), "learnedMoveClimb": moves[0], "learnedMoveSearch": moves[1],
            "learnedMoveTransition": moves[2], "learnedLastsClimb": stay[0], "learnedLastsSearch": stay[1],
            "learnedLastsTransition": stay[2], "learnedStart": "{}\\%, {}\\% e {}\\%".format(*(f"{100 * p:.0f}" for p in start)),
            "learnedFlights": f"{record['flights']:,}".replace(",", "\\,"), "learnedRounds": len(record["loglik_per_second"])}


def draw_loglik(history):
    """The log-likelihood per second after each round of the final training."""
    fig, ax = plt.subplots(figsize=(3.6, 2.2))
    ax.plot(np.arange(1, len(history) + 1), history, color="#333333", marker="o", ms=3, lw=1.2)
    ax.set(xlabel="giro del training", ylabel="log-verosimiglianza\nper secondo")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "loglik.pdf", bbox_inches="tight")


def comparison_tables(compare):
    """The two tables of the appendix, from compare.json (src/phases/compare.py): the votes on all the flights, and ours
    against Vilpellet on the flights both label; then the confusion of our vote against his, in percent of his rows."""
    names = {"climb": r"\sal", "search": r"\ric", "transition": r"\tra"}

    def rows(labellings, agreements, against):
        lines = [" & ".join(["fasi all'ora"] + [f"{l['phases_per_hour']['all']:.0f}" for l in labellings]) + r" \\"]
        for phase in train.PHASES:
            lines.append(" & ".join([f"tempo in {names[phase]}{{}} (\\%)"] + [f"{100 * l['share'][phase]:.0f}" for l in labellings]) + r" \\")
        for phase in train.PHASES:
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
    confusion = "\n".join(" & ".join([names[phase]] + [f"{p:.0f}" for p in row]) + r" \\" for phase, row in zip(train.PHASES, table))
    return {"cmpVotesRows": votes_rows, "cmpHisRows": his_rows, "cmpConfusion": confusion,
            "cmpFlights": f"{every['flights']:,}".replace(",", "\\,"), "cmpHisFlights": f"{his['common_flights']:,}".replace(",", "\\,"),
            "cmpVoteLow": votes[0], "cmpVoteHigh": votes[-1], "cmpHisAgreeHigh": f"{100 * his['agreement'][str(VILPELLET_VOTE)]['same']:.0f}",
            "cmpExample": "--" if his["example_flight"] is None else f"{100 * his['example_flight'][str(VILPELLET_VOTE)]:.0f}"}


def strip(ax, seconds, values, colors, name):
    """One row of the figure: a bar coloured by value."""
    first, last, value = label.runs(values)
    for a, b, v in zip(first, last, value):
        if colors[v] is not None:
            ax.axvspan(seconds[a] / 60, (seconds[b] + 1) / 60, color=colors[v], lw=0)
    ax.set_yticks([])
    ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)


def draw(flight, seconds, symbols, path, voted, his):
    fig = plt.figure(figsize=(7.2, 5.4))
    grid = fig.add_gridspec(9, 2, width_ratios=[1, 1.9], height_ratios=[3, 2.4] + [0.55] * 7, hspace=0.35, wspace=0.42)
    a, b = SHOWN
    shown = (seconds >= a) & (seconds < b)
    x, y, z = (flight[c].to_numpy() for c in "xyz")

    ax = fig.add_subplot(grid[:, 0])
    first, last, phase = label.runs(voted[shown])
    for i, j, p in zip(first, last, phase):
        part = slice(a + i, a + j + 2)
        ax.plot((x[part] - x[a]) / 1000, (y[part] - y[a]) / 1000, color=COLORS[p], lw=1)
    for p in range(3):
        ax.plot([], [], color=COLORS[p], lw=2.5, label=train.PHASES[p])
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.14), frameon=False)
    ax.plot(0, 0, "o", color="#333333", ms=4)
    ax.annotate("inizio", (0, 0), xytext=(6, -2), textcoords="offset points", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("est (km)", fontsize=8)
    ax.set_ylabel("nord (km)", fontsize=8)

    s = np.arange(a, b)
    rows = [fig.add_subplot(grid[0, 1])]
    rows += [fig.add_subplot(grid[i, 1], sharex=rows[0]) for i in range(1, 9)]
    rows[0].plot(s / 60, z[a:b], color="#333333", lw=1)
    rows[0].set_ylabel("quota (m)", fontsize=8)
    turn = variables.turn_rate(x, y)[a - variables.TURN_STEP:b - variables.TURN_STEP]
    rows[1].axhspan(-variables.TURN_MAX, variables.TURN_MAX, color="#dddddd", lw=0)
    rows[1].plot(s / 60, turn, color="#333333", lw=0.6)
    rows[1].set_ylabel("virata\n(rad/s)", fontsize=8)
    for ax, shift, name in zip(rows[2:5], (4, 2, 1), (r"$X^{\mathrm{str}}$ dritto", r"$X^{\mathrm{vz}}$ sale", r"$X^{\mathrm{curv}}$ un lato")):
        strip(ax, seconds[shown], symbols[shown] // shift % 2, [None, "#555555"], name)
    strip(rows[6], seconds[shown], path[shown], COLORS, "Viterbi")
    strip(rows[7], seconds[shown], voted[shown], COLORS, "dopo il voto")
    strip(rows[8], seconds[shown], his[shown], COLORS, "Vilpellet")
    rows[5].set_visible(False)
    for ax in rows[:8]:
        ax.tick_params(labelbottom=False, labelsize=7)
    for ax in rows[2:8]:
        ax.tick_params(bottom=False)
    rows[8].tick_params(labelsize=7)
    rows[8].set_xlabel("minuti dall'inizio del volo", fontsize=8)
    rows[0].set_xlim(a / 60, b / 60)
    fig.savefig(HERE / "flight.pdf", bbox_inches="tight")


def main():
    flight, his = example_flight()
    final = json.loads((train.OUT / "model.json").read_text())
    seconds, symbols, path, voted = phases_of(flight, tuple(np.array(final[name]) for name in ("start", "move", "emit")))
    his = his[seconds]
    draw(flight, seconds, symbols, path, voted, his)
    found = json.loads((variables.OUT / "thresholds.json").read_text())
    counts = [np.array(found[k]) for k in ("turn_counts", "circle_counts", "straight_counts", "same_side_counts")]
    draw_thresholds(counts)
    checks = json.loads((HERE / "checks.json").read_text())
    draw_loglik(final["loglik_per_second"])

    first, last, _ = label.runs(path)
    voted_first, voted_last, _ = label.runs(voted)
    numbers = {
        "phTurnStep": variables.TURN_STEP, "phWindow": variables.WINDOW, "phHalf": variables.WINDOW // 2,
        "phTurnMax": variables.TURN_MAX, "phTurnMaxDeg": f"{np.degrees(variables.TURN_MAX):.0f}",
        "phCircle": f"{2 * np.pi / variables.TURN_MAX:.0f}", "phShare": f"{100 * variables.SHARE:.0f}",
        "phStraightMin": int(np.ceil(variables.SHARE * variables.WINDOW)), "phStrongest": variables.STRONGEST,
        "phStrongestMin": int(np.ceil(variables.SHARE * variables.STRONGEST)), "phFirst": variables.FIRST,
        "phStay": train.STAY, "phTolerance": f"{train.TOLERANCE:.4f}", "phMaxRounds": train.MAX_ROUNDS,
        "phVote": label.VOTE, "phVoteAll": 2 * label.VOTE + 1,
        "exMinutes": f"{len(flight) / 60:.0f}", "exRuns": len(first),
        "exShort": int(np.sum(last - first + 1 < 30)), "exVoted": len(voted_first),
        "exVotedShort": int(np.sum(voted_last - voted_first + 1 < 30)),
        "exAgree": f"{100 * np.mean(label.majority(path, VILPELLET_VOTE) == his):.0f}", "exHisVote": VILPELLET_VOTE,
        **toy_numbers(), **learned_tables(final), **moved_rows(checks["moved"]),
        **threshold_numbers(counts), **missing_seconds(),
        **comparison_tables(json.loads((train.OUT / "compare.json").read_text())),
    }
    for phase, answers in zip(("Climb", "Search", "Transition"), train.ANSWERS):
        numbers["answers" + phase] = " & ".join(f"{p:.2f}" for p in answers)
    lines = ["% written by make.py, do not edit"]
    lines += [rf"\newcommand{{\{name}}}{{{value}}}" for name, value in numbers.items()]
    (HERE / "numbers.tex").write_text("\n".join(lines) + "\n")

    (HERE / "code").mkdir(exist_ok=True)
    for function in (variables.turn_rate, variables.straight_count, variables.same_side_count, variables.three_variables, hmm.expected_counts, hmm.new_model,
                     hmm.best_path_log):
        (HERE / "code" / f"{function.__name__}.py").write_text(inspect.getsource(function))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
