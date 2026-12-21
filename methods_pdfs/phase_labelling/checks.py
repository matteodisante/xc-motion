"""The checks of phase_labelling.tex on FLIGHTS study flights drawn at random. Each check trains the model on them, with
one thing changed at a time, and counts the seconds that change phase. Writes checks.tex and checks.json (the model).

  thresholds  each threshold moved down and up
  holes       a hole of MAX_GAP seconds every 10 * MAX_GAP, about the most that a study flight can have, filled with a
              straight line or with a cubic spline; only in the flights with no missing second, whose truth we know

Run by hand, with the disks plugged in (about two minutes):
    ../xc-lab/common/memguard.sh 10 uv run python -m methods_pdfs.phase_labelling.checks
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from src.clean.clean import MAX_GAP, study_flights
from src.clean.clean import OUT as CLEAN
from src.phases import hmm, label, train, variables

HERE = Path(__file__).parent
FLIGHTS = 400
FILES = 40
SEED = 2026
MOVED = {"TURN_MAX": (0.17, 0.25), "WINDOW": (20, 28, 40), "SHARE": (0.8, 0.95), "STRONGEST": (10, 20, 30),
         "TURN_STEP": (2, 4), "VOTE": (15, 45, 60)}


def draw_flights():
    """FLIGHTS study flights as a list of t, x, y, z: FILES files at random, and as many flights at random from each.
    Reading every file would take minutes; a file holds flights of nearby dates, so 40 files cover all the seasons."""
    study = set(study_flights(pd.read_parquet(CLEAN / "flights.parquet"))["flight_id"])
    paths = sorted((CLEAN / "fixes").glob("part-*.parquet"))
    chosen = np.random.default_rng(SEED).choice(len(paths), FILES, replace=False)
    with Pool(4) as pool:
        parts = pool.starmap(draw_from_file, [(paths[i], study, SEED + i) for i in chosen], chunksize=1)
    return [flight for part in parts for flight in part]


def draw_from_file(path, study, seed):
    fixes = pd.read_parquet(path, columns=["flight_id", "t", "x", "y", "z"])
    ids = fixes["flight_id"].unique()
    ids = ids[np.isin(ids, list(study))]
    ids = np.random.default_rng(seed).choice(ids, min(len(ids), FLIGHTS // FILES), replace=False)
    fixes = fixes[fixes["flight_id"].isin(ids)]
    return [f[["t", "x", "y", "z"]].to_numpy(float).T for _, f in fixes.groupby("flight_id", sort=False)]


def set_threshold(name, value):
    setattr(label if name == "VOTE" else variables, name, value)
    variables.FIRST = variables.TURN_STEP + variables.WINDOW // 2
    variables.SHORTEST = variables.FIRST + variables.WINDOW // 2 + variables.TURN_STEP


def fit(symbols):
    """The rounds of train.train() on a list of flights: the model and the number of rounds."""
    model = train.first_model()
    for round_ in range(1, train.MAX_ROUNDS + 1):
        counts = [hmm.expected_counts(s, *model)[:3] for s in symbols]
        updated = hmm.new_model(*(sum(c) for c in zip(*counts)))
        change = max(np.abs(new - old).max() for new, old in zip(updated, model))
        model = updated
        if change < train.TOLERANCE:
            return model, round_
    raise RuntimeError("not converged")


def phases_of(flights, model=None):
    """Phase of every second of every flight (-1 where there is none), the model and the rounds of its training."""
    made = [variables.flight_symbols(*flight) for flight in flights]
    rounds = 0
    if model is None:
        model, rounds = fit([symbols for _, symbols in made if len(symbols)])
    out = []
    for (seconds, symbols), flight in zip(made, flights):
        phase = np.full(int(flight[0][-1]) + 1, -1)
        if len(symbols):
            phase[seconds.astype(int)] = label.majority(hmm.best_path(symbols, *model), label.VOTE)  # read now: VOTE may be moved
        out.append(phase)
    return out, model, rounds


def compare(old, new):
    """Percent of the seconds that change phase, among those that have one in both."""
    old, new = np.concatenate(old), np.concatenate(new)
    both = (old >= 0) & (new >= 0)
    return 100 * np.mean(old[both] != new[both])


def search_rate(flights, phases):
    """Mean vertical velocity in search, m/s."""
    rates = []
    for (t, _, _, z), phase in zip(flights, phases):
        height = np.interp(np.arange(len(phase)), t, z)
        rates.append(np.gradient(height)[phase == 1])
    return np.concatenate(rates).mean()


def describe(phases):
    """Phases per hour, and percent of the time in climb, search and transition."""
    runs = sum(len(label.runs(p[p >= 0])[0]) for p in phases if np.any(p >= 0))
    share = np.bincount(np.concatenate([p[p >= 0] for p in phases]), minlength=3)
    return runs / (share.sum() / 3600), 100 * share / share.sum()


def move_threshold(job):
    flights, name, value, reference = job
    before = getattr(label if name == "VOTE" else variables, name)
    set_threshold(name, value)
    phases, _, _ = phases_of(flights)
    set_threshold(name, before)
    per_hour, share = describe(phases)
    return name, value, compare(reference, phases), per_hour, share, search_rate(flights, phases)


def fill_holes(job):
    """Percent of the seconds that change phase when the flights have holes filled by a line or by a spline."""
    flights, kind, model = job
    broken = []
    for t, *track in flights:
        keep = np.ones(len(t), bool)
        for a in range(30, len(t) - 60, 10 * MAX_GAP):
            keep[a + 1:a + MAX_GAP] = False
        if kind == "Line":
            broken.append((t, *(np.interp(t, t[keep], c[keep]) for c in track)))
        else:
            broken.append((t, *(CubicSpline(t[keep], c[keep])(t) for c in track)))
    truth, _, _ = phases_of(flights, model)
    phases, _, _ = phases_of(broken, model)
    truth, phases = np.concatenate(truth), np.concatenate(phases)
    return kind, 100 * np.mean(truth != phases), 100 * np.mean(phases[truth == 0] != 0)


def main():
    flights = draw_flights()
    reference, model, rounds = phases_of(flights)
    per_hour, share = describe(reference)
    numbers = {"chFlights": len(flights), "chRounds": rounds, "chPerHour": f"{per_hour:.0f}",
               "chShare": " & ".join(f"{s:.0f}" for s in share), "chSearch": f"{share[1]:.0f}",
               "chSearchRate": f"{search_rate(flights, reference):+.1f}"}
    whole = [f for f in flights if len(f[0]) == f[0][-1] + 1]
    numbers["holeFlights"] = len(whole)
    moves = [(flights, name, value, reference) for name, values in MOVED.items() for value in values]
    with Pool(8) as pool:
        holes = pool.map_async(fill_holes, [(whole, kind, model) for kind in ("Line", "Spline")], chunksize=1)
        moved = pool.map(move_threshold, moves, chunksize=1)
        for kind, changed, climb in holes.get():
            numbers[f"hole{kind}"] = f"{changed:.1f}"
            numbers[f"hole{kind}Climb"] = f"{climb:.1f}"
    rows = []
    for name, value, changed, per_hour, share, rate in moved:
        rows.append({"threshold": name, "value": value, "changed": changed, "per_hour": per_hour,
                     "share": share.tolist(), "search_rate": rate})
        print(name, value, f"changed {changed:.1f}%, {per_hour:.1f} phases per hour", share.round(1), f"{rate:+.2f} m/s in search")
    lines = ["% written by checks.py, do not edit"]
    lines += [rf"\newcommand{{\{name}}}{{{value}}}" for name, value in numbers.items()]
    (HERE / "checks.tex").write_text("\n".join(lines) + "\n")
    (HERE / "checks.json").write_text(json.dumps({"model": [m.tolist() for m in model], "moved": rows}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
