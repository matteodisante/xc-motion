"""Numbers of the section Fasi del volo, written to phases.tex as LaTeX commands. The thresholds are the constants of
src/phases/ (variables.py, label.py, train.py); what the data found, the model, the comparisons and the checks come from
the files written by the steps of the phases (thresholds.json, model.json, compare.json) and from the checks of the
method note (methods_pdfs/phase_labelling/checks.json and checks.tex, which are not rerun here).

Run from the repository folder: uv run python -m report.numbers.phases
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from report.numbers.clean import count
from src.clean.clean import OUT as CLEAN
from src.clean.clean import study_flights
from src.phases import compare, label, thresholds, train, variables
from src.phases.hmm import best_path

NOTE = Path(__file__).parents[2] / "methods_pdfs/phase_labelling"
HIS_VOTE = 45  # s on each side, the vote in the code of Vilpellet: the comparison with him is made with his parameters


def example_flight():
    """The flight of compare.EXAMPLE: its cleaned fixes on every second (t, x, y, z), and from second `seconds[0]` on
    its symbols, its Viterbi path and the path after the vote (the first seconds have no complete window)."""
    for part in sorted((CLEAN / "fixes").glob("part-*.parquet")):
        if compare.EXAMPLE in pq.read_table(part, columns=["flight_id"])["flight_id"].to_numpy():
            fixes = pd.read_parquet(part, columns=["flight_id", "t", "x", "y", "z"],
                                    filters=[("flight_id", "==", compare.EXAMPLE)])
            break
    t, x, y, z = variables.on_every_second(*(fixes[c].to_numpy(float) for c in ["t", "x", "y", "z"]))
    seconds, symbols = variables.flight_symbols(*(fixes[c].to_numpy(float) for c in ["t", "x", "y", "z"]))
    record = json.loads((train.OUT / "model.json").read_text())
    path = best_path(symbols, *(np.array(record[name]) for name in ["start", "move", "emit"]))
    return {"t": t, "x": x, "y": y, "z": z, "seconds": seconds, "symbols": symbols, "path": path,
            "voted": label.majority(path)}


def checks_baseline():
    """The numbers of the checks on 400 flights with the thresholds in use (checks.tex): flights, phases per hour,
    percent of the time in climb and in search, mean vertical speed in search (m/s). They are not in checks.json."""
    text = (NOTE / "checks.tex").read_text()
    value = {name: value for name, value in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", text)}
    climb, search, _ = (float(s) for s in value["chShare"].split("&"))
    return int(value["chFlights"]), float(value["chPerHour"]), climb, search, value["chSearchRate"]


def main():
    thresholds_found = json.loads((train.OUT / "thresholds.json").read_text())
    counts = [np.array(thresholds_found[k]) for k in ("turn_counts", "circle_counts")]
    straight = np.array(thresholds_found["straight_counts"])  # windows by number of weak turns (the last: all weak)
    found_turn = {}
    for name, smooth in (("FoundTurnLow", 0.01), ("FoundTurnHigh", 0.05), ("FoundTurn", thresholds.SMOOTH)):
        thresholds.SMOOTH = smooth  # the last one is the value in use
        found_turn[name] = f"{thresholds.turn_threshold(counts[0]):.2f}"

    model = json.loads((train.OUT / "model.json").read_text())
    start, move, emit = (np.array(model[name]) for name in ["start", "move", "emit"])
    top = emit.argmax(axis=0)  # the most likely phase of each symbol
    other = max(emit[i, s] for s in range(8) for i in range(3) if i != top[s])  # a phase gives it to another one's symbol
    free = (len(start) - 1) + move.shape[0] * (move.shape[1] - 1) + emit.shape[0] * (emit.shape[1] - 1)

    study = study_flights(pd.read_parquet(CLEAN / "flights.parquet"))
    cmp = json.loads((train.OUT / "compare.json").read_text())
    every, his = cmp["all_flights"], cmp["vilpellet"]
    low, high = (every["labelling"][f"vote_{v}"] for v in (cmp["votes"][0], cmp["votes"][-1]))
    base = every["labelling"][f"vote_{label.VOTE}"]
    assert cmp["reference_vote"] == label.VOTE and cmp["votes"][-1] == HIS_VOTE
    agree = every["agreement"]
    lowest, highest = (agree[f"{v}_vs_{label.VOTE}"] for v in (cmp["votes"][0], cmp["votes"][-1]))
    his_vote = his["labelling"][f"vote_{HIS_VOTE}"]
    his_ours = his["labelling"][f"vote_{label.VOTE}"]
    tried = json.load(open(NOTE / "checks.json"))["moved"]
    flights, _, climb, _, search_rate = checks_baseline()
    hole = dict(re.findall(r"\\newcommand\{\\(hole\w+)\}\{(.*)\}", (NOTE / "checks.tex").read_text()))
    paper = next(m for m in tried if m["threshold"] == "STRONGEST" and m["value"] == variables.WINDOW)
    search = [m["share"][1] for m in tried if m["threshold"] != "VOTE"]
    ex = example_flight()
    runs_first, runs_last, _ = label.runs(ex["path"])
    voted_first, _, _ = label.runs(ex["voted"])

    numbers = {
        "Window": variables.WINDOW, "Half": variables.WINDOW // 2, "TurnMax": variables.TURN_MAX,
        "TurnMaxDeg": f"{np.degrees(variables.TURN_MAX):.0f}", "Circle": f"{2 * np.pi / variables.TURN_MAX:.0f}",
        "Share": f"{100 * variables.SHARE:.0f}", "StraightMin": int(np.ceil(variables.SHARE * variables.WINDOW)),
        "Strongest": variables.STRONGEST, "StrongestMin": int(np.ceil(variables.SHARE * variables.STRONGEST)),
        "TurnStep": variables.TURN_STEP, "First": variables.FIRST, "Vote": label.VOTE, "VoteAll": 2 * label.VOTE + 1,
        "Stay": train.STAY, "Tolerance": f"{train.TOLERANCE:.4f}",
        **found_turn, "FoundCircle": thresholds.circle_time(counts[1]),
        "Flights": count(model["flights"]), "Rounds": len(model["loglik_per_second"]), "Free": free,
        "SevenInClimb": f"{100 * emit[0, 7]:.0f}", "SixInTransition": f"{100 * emit[2, 6]:.0f}",
        "OtherMax": f"{100 * other:.2f}",
        "Missing": f"{100 * (1 - (study['n_kept'] - 1).sum() / study['duration_s'].sum()):.1f}",
        "MissingNone": f"{100 * np.mean(study['max_gap'] <= 1):.0f}",
        "PerHour": f"{base['phases_per_hour']['all']:.0f}",
        **{f"{p.capitalize()}Share": f"{100 * base['share'][p]:.0f}" for p in train.PHASES},
        **{f"{p.capitalize()}Median": f"{base['median_duration_s'][p]:.0f}" for p in train.PHASES},
        "VoteLow": cmp["votes"][0], "VoteHigh": cmp["votes"][-1],
        "VoteAgreeLow": f"{100 * lowest['same']:.0f}",
        "VoteAgreeHigh": f"{100 * highest['same']:.0f}",
        "VotePten": f"{100 * min(a['flight_p10'] for a in agree.values()):.0f}",
        "PerHourLow": f"{low['phases_per_hour']['all']:.0f}", "PerHourHigh": f"{high['phases_per_hour']['all']:.0f}",
        "ClimbMedianLow": f"{low['median_duration_s']['climb']:.0f}",
        "ClimbMedianHigh": f"{high['median_duration_s']['climb']:.0f}",
        "VoteShareMove": f"{100 * max(abs(l['share'][p] - base['share'][p]) for l in (low, high) for p in train.PHASES):.1f}",
        "HisFlights": count(his["common_flights"]),
        "HisAgree": f"{100 * his['agreement'][str(label.VOTE)]['same']:.0f}",
        "HisAgreeHigh": f"{100 * his['agreement'][str(HIS_VOTE)]['same']:.0f}", "HisVote": HIS_VOTE,
        "HisPerHour": f"{his['labelling']['vilpellet']['phases_per_hour']['all']:.0f}",
        "OurPerHourHigh": f"{his_vote['phases_per_hour']['all']:.0f}",
        "HisClimbMedian": f"{his['labelling']['vilpellet']['median_duration_s']['climb']:.0f}",
        "OurClimbMedianHigh": f"{his_vote['median_duration_s']['climb']:.0f}",
        "HisSearchShare": f"{100 * his['labelling']['vilpellet']['share']['search']:.0f}",
        "OurSearchShare": f"{100 * his_ours['share']['search']:.0f}",
        "OurSearchShareHigh": f"{100 * his_vote['share']['search']:.1f}",
        "HisSearchShareHigh": f"{100 * his['labelling']['vilpellet']['share']['search']:.1f}",
        "ShareAll": f"{100 * straight[-1] / straight.sum():.0f}",
        "HoleLine": hole["holeLine"], "HoleSpline": hole["holeSpline"],
        "ChecksFlights": flights, "MovedMost": f"{max(m['changed'] for m in tried):.0f}",
        "SearchLow": f"{min(search):.0f}", "SearchHigh": f"{max(search):.0f}", "ChecksClimb": f"{climb:.0f}",
        "ChecksSearchRate": search_rate, "PaperChanged": f"{paper['changed']:.1f}",
        "PaperClimb": f"{paper['share'][0]:.0f}", "PaperSearch": f"{paper['share'][1]:.0f}",
        "PaperSearchRate": f"{paper['search_rate']:+.1f}",
        "ExMinutes": f"{len(ex['t']) / 60:.0f}", "ExRuns": len(runs_first),
        "ExShort": int(np.sum(runs_last - runs_first + 1 < variables.WINDOW)), "ExVoted": len(voted_first),
    }
    lines = ["% written by report/numbers/phases.py, do not edit"]
    lines += [rf"\newcommand{{\phases{name}}}{{{value}}}" for name, value in numbers.items()]
    Path(__file__).with_suffix(".tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
