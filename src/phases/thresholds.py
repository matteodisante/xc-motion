"""Before step 1 of the phases: what the flights say about the thresholds of src/phases/variables.py.

  TURN_MAX  the turn where the density of |turn| bends from convex to concave: below it there is the wobble of
            straight flight, above it the circles in the thermals (the rule of Vilpellet, sec. VIII.2)
  WINDOW    it must hold a full circle: the median time of a circle is the least it can be
  STRAIGHT_SHARE, ONE_WAY_SHARE
            no estimate, a check: how many windows have 0, 1, 2, ... weak turns, and turns to the same side. A good
            threshold falls where there are few windows, so that few seconds are in the balance

It changes nothing by itself: the thresholds are the constants in src/phases/variables.py. If the values found here differ,
write them there and run this again, because the check of the shares uses the other two.

Input: the study flights of src/clean/clean.py.
Output: /Volumes/SSD_DATA/xc-motion/phases/thresholds.json with the two values and the counts behind them.

Run: ../xc-lab/common/memguard.sh 8 uv run python -m src.phases.thresholds
"""
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter1d

from src.clean.clean import OUT as CLEAN
from src.clean.clean import study_flights
from src.phases import variables

BIN = 0.005
"""rad/s, bins of the histogram of |turn|"""
BINS = 240
"""up to 1.2 rad/s, a circle in 5 s"""
SMOOTH = 0.03
"""rad/s, width of the Gaussian that smooths the density"""
LONGEST_CIRCLE = 60
"""s, a slower turn is not a circle"""


def circle_times(turn):
    """From each second, the seconds needed to turn by 360 degrees; only where LONGEST_CIRCLE is enough."""
    turned = np.concatenate([[0.0], np.cumsum(turn)])
    times = np.zeros(len(turned), int)
    for k in range(LONGEST_CIRCLE, 0, -1):  # the shortest time is written last
        full = np.abs(turned[k:] - turned[:-k]) >= 2 * np.pi - 1e-6  # rounding of the sum
        times[:-k][full] = k
    return times[times > 0]


def flight_counts(t, x, y):
    """The four histograms of one flight: |turn|, time of a circle, weak turns and same-side turns of a window."""
    _, x, y, _ = variables.on_every_second(t, x, y, y)
    turn = variables.turn_rate(x, y)
    windows = sliding_window_view(turn, variables.WINDOW)
    bins = np.minimum((np.abs(turn) / BIN).astype(int), BINS)  # the last one collects all the faster turns
    return (np.bincount(bins, minlength=BINS + 1),
            np.bincount(circle_times(turn), minlength=LONGEST_CIRCLE + 1),
            np.bincount(variables.straight_count(windows), minlength=variables.WINDOW + 1),
            np.bincount(variables.same_side_count(windows), minlength=variables.STRONGEST + 1))


def add(counts):
    """Sum of the histograms of many flights, one kind at a time."""
    return [sum(kind) for kind in zip(*counts)]


def counts_of_part(job):
    """The histograms of the study flights of one file of cleaned fixes, or None if it has none."""
    path, study = job
    fixes = pd.read_parquet(path, columns=["flight_id", "t", "x", "y"])
    fixes = fixes[fixes["flight_id"].isin(study)]
    counts = []
    for _, f in fixes.groupby("flight_id", sort=False):
        t, x, y = (f[c].to_numpy(float) for c in ["t", "x", "y"])
        if t[-1] - t[0] >= variables.SHORTEST:
            counts.append(flight_counts(t, x, y))
    return add(counts) if counts else None


def turn_density(counts, smooth=SMOOTH):
    """Centres of the bins of |turn|, smoothed density, and its second derivative (up to a constant factor).
    The bins are reflected at 0, as the density of the turn is the same to the left and to the right."""
    density = counts[:BINS] / counts.sum() / BIN
    centres = (np.arange(BINS) + 0.5) * BIN
    width = smooth / BIN
    return centres, gaussian_filter1d(density, width), gaussian_filter1d(density, width, order=2)


def turn_threshold(counts, smooth=SMOOTH):
    """The first |turn| where the density goes from convex to concave."""
    centres, _, bend = turn_density(counts, smooth)
    crossings = np.flatnonzero((bend[:-1] > 0) & (bend[1:] <= 0))
    return float(centres[crossings[0]] + BIN / 2)


def circle_time(counts):
    """Median time of a full circle, s."""
    return int(np.searchsorted(np.cumsum(counts), counts.sum() / 2))


def main():
    study = set(study_flights(pd.read_parquet(CLEAN / "flights.parquet"))["flight_id"])
    jobs = [(path, study) for path in sorted((CLEAN / "fixes").glob("part-*.parquet"))]
    with Pool(8) as pool:
        turn, circle, straight, same_side = add([c for c in pool.imap_unordered(counts_of_part, jobs) if c])
    found = {"turn_max": turn_threshold(turn), "circle_time": circle_time(circle),
             "turn_counts": turn.tolist(), "circle_counts": circle.tolist(),
             "straight_counts": straight.tolist(), "same_side_counts": same_side.tolist()}
    variables.OUT.mkdir(parents=True, exist_ok=True)
    (variables.OUT / "thresholds.json").write_text(json.dumps(found, indent=1))
    print(f"TURN_MAX: found {found['turn_max']:.3f} rad/s, in use {variables.TURN_MAX}")
    print(f"WINDOW: a circle takes {found['circle_time']} s, in use {variables.WINDOW}")
    print("shares: percent of windows with 0, 1, 2, ... weak turns, then turns to the same side")
    print("  ", (100 * straight / straight.sum()).round(1))
    print("  ", (100 * same_side / same_side.sum()).round(1))


if __name__ == "__main__":
    main()
