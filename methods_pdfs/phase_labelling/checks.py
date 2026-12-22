"""How much the choices of src/phases matter, on FLIGHTS study flights drawn at random: one thing is changed at a time,
and we count the seconds that change phase. Writes checks.json, read by the scripts of the report and of the note.

  thresholds  each threshold moved down and up
  holes       a hole of MAX_GAP seconds every 10 * MAX_GAP, about the most that a study flight can have, filled with a
              straight line or with a cubic spline; only in the flights with no missing second, whose truth we know

Run by hand, with the disks plugged in (about one minute):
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
from src.phases import label, variables

HERE = Path(__file__).parent
FLIGHTS = 400
FILES = 40
SEED = 2026
MOVED = {"TURN_MAX": (0.17, 0.25), "WINDOW": (20, 28, 40), "STRAIGHT_SHARE": (0.8, 0.95), "ONE_WAY_SHARE": (0.8, 0.95),
         "STRONGEST": (10, 20, 30), "TURN_STEP": (2, 4), "VOTE": (15, 45, 60)}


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


def phases_of(flights):
    """Phase of every second of every flight (-1 where there is none)."""
    out = []
    for flight in flights:
        seconds, symbols = variables.flight_symbols(*flight)
        phase = np.full(int(flight[0][-1]) + 1, -1)
        if len(symbols):
            phase[seconds.astype(int)] = label.majority(label.rule(symbols), label.VOTE)  # read now: VOTE may be moved
        out.append(phase)
    return out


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
    phases = phases_of(flights)
    set_threshold(name, before)
    per_hour, share = describe(phases)
    return name, value, compare(reference, phases), per_hour, share, search_rate(flights, phases)


def fill_holes(job):
    """Percent of the seconds that change phase when the flights have holes filled by a line or by a spline."""
    flights, kind = job
    broken = []
    for t, *track in flights:
        keep = np.ones(len(t), bool)
        for a in range(30, len(t) - 60, 10 * MAX_GAP):
            keep[a + 1:a + MAX_GAP] = False
        if kind == "Line":
            broken.append((t, *(np.interp(t, t[keep], c[keep]) for c in track)))
        else:
            broken.append((t, *(CubicSpline(t[keep], c[keep])(t) for c in track)))
    return kind.lower(), compare(phases_of(flights), phases_of(broken))


def main():
    flights = draw_flights()
    reference = phases_of(flights)
    per_hour, share = describe(reference)
    whole = [f for f in flights if len(f[0]) == f[0][-1] + 1]
    moves = [(flights, name, value, reference) for name, values in MOVED.items() for value in values]
    with Pool(8) as pool:
        holes = pool.map_async(fill_holes, [(whole, kind) for kind in ("Line", "Spline")], chunksize=1)
        moved = pool.map(move_threshold, moves, chunksize=1)
        holes = dict(holes.get())
    rows = []
    for name, value, changed, moved_per_hour, moved_share, rate in moved:
        rows.append({"threshold": name, "value": value, "changed": changed, "per_hour": moved_per_hour,
                     "share": moved_share.tolist(), "search_rate": rate})
        print(name, value, f"changed {changed:.1f}%, {moved_per_hour:.1f} phases per hour", moved_share.round(1), f"{rate:+.2f} m/s in search")
    found = {"flights": len(flights), "hole_flights": len(whole), "holes": holes, "moved": rows,
             "in_use": {"per_hour": per_hour, "share": share.tolist(), "search_rate": search_rate(flights, reference)}}
    (HERE / "checks.json").write_text(json.dumps(found, indent=1))
    print({key: value for key, value in found.items() if key != "moved"})


if __name__ == "__main__":
    main()
