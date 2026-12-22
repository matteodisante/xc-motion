"""Numbers of the section on the phases, written to phases.tex as LaTeX commands. The thresholds are the constants of
src/phases/ (variables.py, label.py); the rest comes from the files written by the steps and checks of the phases
(thresholds.json, compare.json, phases.parquet, hmm/) and by methods_pdfs/phase_labelling/checks.py (checks.json, which
is not rerun here).

Run from the repository folder: uv run python -m report.numbers.phases
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from report.numbers.clean import count
from src.clean.clean import OUT as CLEAN
from src.clean.clean import study_flights
from src.phases import compare, label, thresholds, variables
from src.phases.hmm import check as hmm
from src.phases.label import PHASES
from src.phases.variables import OUT
from src.terrain.terrain import OUT as TERRAIN

CHECKS = Path(__file__).parents[2] / "methods_pdfs/phase_labelling/checks.json"


def example_flight():
    """The flight of compare.EXAMPLE: its cleaned fixes on every second (t, x, y, z), and from second `seconds[0]` on
    its symbols and its phases before and after the vote (the first seconds have no complete window)."""
    fixes = pd.read_parquet(CLEAN / "fixes", columns=["t", "x", "y", "z"], filters=[("flight_id", "==", compare.EXAMPLE)])
    track = [fixes[c].to_numpy(float) for c in ["t", "x", "y", "z"]]
    t, x, y, z = variables.on_every_second(*track)
    seconds, symbols = variables.flight_symbols(*track)
    path = label.rule(symbols)
    return {"t": t, "x": x, "y": y, "z": z, "seconds": seconds, "symbols": symbols, "path": path,
            "voted": label.majority(path)}


def durations():
    """One row per phase of the study flights: flight_id, phase, duration (s) and `inside`, False for the first and the
    last phase of each flight, which are cut by its ends (as in src/phases/compare.py)."""
    runs = pd.read_parquet(OUT / "phases.parquet")
    runs["phase"] = runs["phase"].astype("category")
    runs["duration"] = runs["t_end"] - runs["t_start"] + 1
    flight = runs["flight_id"]
    runs["inside"] = (flight == flight.shift()) & (flight == flight.shift(-1))
    return runs[["flight_id", "phase", "duration", "inside"]]


def climb_by_terrain(runs):
    """Percent of the time in climb in each class of terrain, without the mixed flights."""
    terrain = pd.read_parquet(TERRAIN / "flights.parquet", columns=["flight_id", "terrain"]).set_index("flight_id")["terrain"]
    seconds = runs.groupby([runs["flight_id"].map(terrain), "phase"], observed=True)["duration"].sum().unstack()
    return (seconds["climb"] / seconds.sum(axis=1) * 100).drop("mixed")  # in this order: 100 * seconds overflows an int32


def digits(share):
    """A share close to 1 as a percent, with one decimal."""
    return f"{100 * share:.1f}"


def main():
    found = json.loads((OUT / "thresholds.json").read_text())
    turn, circle, straight = (np.array(found[k]) for k in ("turn_counts", "circle_counts", "straight_counts"))
    model = json.loads((OUT / "hmm/model.json").read_text())
    move, emit = np.array(model["move"]), np.array(model["emit"])
    of_rule = label.rule(np.arange(8))
    assert np.array_equal(emit.argmax(axis=0), of_rule), "the HMM gives a symbol to another phase than the rule"
    other = max(emit[i, s] for s in range(8) for i in range(3) if i != of_rule[s])  # a phase shows a symbol of another one
    free = 2 + move.shape[0] * (move.shape[1] - 1) + emit.shape[0] * (emit.shape[1] - 1)
    same = json.loads((OUT / "hmm/compare.json").read_text())

    study = study_flights(pd.read_parquet(CLEAN / "flights.parquet"))
    cmp = json.loads((OUT / "compare.json").read_text())
    every, his = cmp["all_flights"], cmp["vilpellet"]
    low, high = (every["labelling"][f"vote_{v}"] for v in (cmp["votes"][0], cmp["votes"][-1]))
    base = every["labelling"][f"vote_{label.VOTE}"]
    assert cmp["reference_vote"] == label.VOTE and cmp["votes"][-1] == compare.HIS_VOTE
    his_vote = his["labelling"][f"vote_{compare.HIS_VOTE}"]
    his_ours = his["labelling"][f"vote_{label.VOTE}"]
    symbols = np.array(every["symbol_seconds"])
    checks = json.loads(CHECKS.read_text())
    tried, in_use = checks["moved"], checks["in_use"]
    paper = next(m for m in tried if m["threshold"] == "STRONGEST" and m["value"] == variables.WINDOW)
    not_vote = [m["share"] for m in tried if m["threshold"] != "VOTE"] + [in_use["share"]]
    climb, search = ([share[i] for share in not_vote] for i in (0, 1))
    runs = durations()
    inside = runs[runs["inside"]]
    short = inside["duration"] < variables.WINDOW
    terrain = climb_by_terrain(runs)
    ex = example_flight()
    runs_first, runs_last, _ = label.runs(ex["path"])
    voted_first, _, _ = label.runs(ex["voted"])

    numbers = {
        "Window": variables.WINDOW, "Half": variables.WINDOW // 2, "TurnMax": variables.TURN_MAX,
        "TurnMaxDeg": f"{np.degrees(variables.TURN_MAX):.0f}", "Circle": f"{2 * np.pi / variables.TURN_MAX:.0f}",
        "Share": f"{100 * variables.STRAIGHT_SHARE:.0f}", "StraightMin": int(np.ceil(variables.STRAIGHT_SHARE * variables.WINDOW)),
        "Strongest": variables.STRONGEST, "StrongestMin": int(np.ceil(variables.ONE_WAY_SHARE * variables.STRONGEST)),
        "TurnStep": variables.TURN_STEP, "First": variables.FIRST, "Vote": label.VOTE, "VoteAll": 2 * label.VOTE + 1,
        "FoundTurnLow": f"{thresholds.turn_threshold(turn, 0.01):.2f}", "FoundTurnHigh": f"{thresholds.turn_threshold(turn, 0.05):.2f}",
        "FoundCircle": thresholds.circle_time(circle),
        "CircleInWindow": f"{100 * circle[:variables.WINDOW + 1].sum() / circle.sum():.0f}",
        "Flights": count(every["flights"]),
        "OneInSearch": f"{100 * symbols[1] / symbols[of_rule == 1].sum():.0f}",
        "SixInTransition": f"{100 * symbols[6] / symbols[of_rule == 2].sum():.0f}",
        "HmmStay": hmm.STAY, "HmmTolerance": f"{hmm.TOLERANCE:.4f}", "HmmRounds": len(model["loglik_per_second"]),
        "HmmFree": free, "HmmOtherMax": f"{100 * other:.2f}", "HmmSame": digits(same["same_after_vote"]),
        "HmmFlight": digits(same["flight_p01"]),
        "Missing": f"{100 * (1 - (study['n_kept'] - 1).sum() / study['duration_s'].sum()):.1f}",
        "MissingNone": f"{100 * np.mean(study['max_gap'] <= 1):.0f}",
        "PerHour": f"{base['phases_per_hour']['all']:.0f}",
        **{f"{p.capitalize()}Share": f"{100 * base['share'][p]:.0f}" for p in PHASES},
        "ClimbMedian": f"{base['median_duration_s']['climb']:.0f}",
        "VoteLow": cmp["votes"][0], "VoteHigh": cmp["votes"][-1],
        "VoteAgree": f"{100 * min(a['same'] for a in every['agreement'].values()):.0f}",
        "PerHourLow": f"{low['phases_per_hour']['all']:.0f}", "PerHourHigh": f"{high['phases_per_hour']['all']:.0f}",
        "ClimbMedianLow": f"{low['median_duration_s']['climb']:.0f}",
        "ClimbMedianHigh": f"{high['median_duration_s']['climb']:.0f}",
        "VoteShareMove": f"{100 * max(abs(l['share'][p] - base['share'][p]) for l in (low, high) for p in PHASES):.1f}",
        "HisFlights": count(his["common_flights"]),
        "HisAgree": f"{100 * his['agreement'][str(label.VOTE)]['same']:.0f}",
        "HisAgreeHigh": f"{100 * his['agreement'][str(compare.HIS_VOTE)]['same']:.0f}", "HisVote": compare.HIS_VOTE,
        "HisPerHour": f"{his['labelling']['vilpellet']['phases_per_hour']['all']:.0f}",
        "OurPerHourHigh": f"{his_vote['phases_per_hour']['all']:.0f}",
        "HisClimbMedian": f"{his['labelling']['vilpellet']['median_duration_s']['climb']:.0f}",
        "OurClimbMedianHigh": f"{his_vote['median_duration_s']['climb']:.0f}",
        "HisSearchShare": f"{100 * his['labelling']['vilpellet']['share']['search']:.0f}",
        "OurSearchShare": f"{100 * his_ours['share']['search']:.0f}",
        "OurSearchShareHigh": f"{100 * his_vote['share']['search']:.1f}",
        "HisSearchShareHigh": f"{100 * his['labelling']['vilpellet']['share']['search']:.1f}",
        "ShortPhases": f"{100 * short.mean():.0f}",
        "ShortSearch": f"{100 * short[inside['phase'] == 'search'].mean():.0f}",
        "TerrainClimbLow": f"{terrain.min():.0f}", "TerrainClimbHigh": f"{terrain.max():.0f}",
        "ShareAll": f"{100 * straight[-1] / straight.sum():.0f}",
        "HoleLine": f"{checks['holes']['line']:.1f}", "HoleSpline": f"{checks['holes']['spline']:.1f}",
        "ChecksFlights": checks["flights"], "MovedMost": f"{max(m['changed'] for m in tried):.0f}",
        "SearchLow": f"{min(search):.0f}", "SearchHigh": f"{max(search):.0f}", "ClimbLow": f"{min(climb):.0f}",
        "ClimbHigh": f"{max(climb):.0f}", "ChecksClimb": f"{in_use['share'][0]:.0f}",
        "ChecksSearchRate": f"{in_use['search_rate']:+.1f}", "PaperChanged": f"{paper['changed']:.1f}",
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
