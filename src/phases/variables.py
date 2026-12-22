"""Step 1 of the phases: three questions. Every second of a flight becomes one symbol from 0 to 7.

The symbol packs the three yes/no variables of Vilpellet (arXiv:2601.01293, sec. VIII.2), each one an answer about
the 30 s around that second:
  straight   is the pilot going straight?
  rising     is the pilot higher at the end than at the start?
  one_way    does the pilot keep turning to the same side?

Input: the study flights of src/clean/clean.py. They are logged at 1 Hz with a few missing seconds (gaps up to
10 s); on_every_second() fills them with a straight line, only here: the cleaned data stay as they are.
The first and last 18 s of a flight get no symbol (and no phase): half a window, and 3 s for the turn.

Output: /Volumes/SSD_DATA/xc-motion/phases/symbols/part-NNNNN.parquet with flight_id, t, symbol, one row per second,
the seconds of a flight in order and its rows together.

Run: ../xc-lab/common/memguard.sh 8 uv run python -m src.phases.variables
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.clean.clean import OUT as CLEAN
from src.clean.clean import study_flights

OUT = Path("/Volumes/SSD_DATA/xc-motion/phases")

TURN_STEP = 3
"""s, the turn compares the direction of the last 3 s with that of the next 3 s"""
WINDOW = 30
"""s, even; it must hold a full circle in a thermal, and half of them take less than 27 s (src/phases/thresholds.py)"""
TURN_MAX = 0.21
"""rad/s, below it the pilot goes straight; found by src/phases/thresholds.py, the same as Vilpellet's"""
STRAIGHT_SHARE = 0.9
"""straight: the share of the window with a weak turn, 27 s of 30"""
STRONGEST = 15
"""one_way looks only at the strongest turns of the window, half of them"""
ONE_WAY_SHARE = 0.9
"""one_way: the share of the strongest turns that go to the same side, 14 of 15"""

FIRST = TURN_STEP + WINDOW // 2
"""the first second with a complete window"""
SHORTEST = FIRST + WINDOW // 2 + TURN_STEP
"""s, a flight must last longer than this to have symbols"""


def on_every_second(t, x, y, z):
    """The track at every second 0, 1, 2, ...; a missing second lies on the line between its neighbours."""
    seconds = np.arange(t[0], t[-1] + 1)
    return seconds, np.interp(seconds, t, x), np.interp(seconds, t, y), np.interp(seconds, t, z)


def turn_rate(x, y):
    """Turn at each second in rad/s, positive to the left. The first and last TURN_STEP seconds
    have none: turn[i] belongs to second i + TURN_STEP."""
    dx = x[TURN_STEP:] - x[:-TURN_STEP]
    dy = y[TURN_STEP:] - y[:-TURN_STEP]
    direction = np.arctan2(dy, dx)
    change = direction[TURN_STEP:] - direction[:-TURN_STEP]
    change = (change + np.pi) % (2 * np.pi) - np.pi  # the short way round, between -pi and pi
    return change / TURN_STEP


def straight_count(turns):
    """How many turns of each window are weak."""
    return np.sum(np.abs(turns) < TURN_MAX, axis=1)


def same_side_count(turns):
    """Of the STRONGEST turns of each window, how many go to the more frequent side."""
    order = np.argsort(-np.abs(turns), axis=1)[:, :STRONGEST]
    strongest = np.take_along_axis(turns, order, axis=1)
    return np.maximum(np.sum(strongest > 0, axis=1), np.sum(strongest < 0, axis=1))


def three_variables(x, y, z):
    """straight, rising, one_way at the seconds FIRST, FIRST + 1, ... The window of second s goes
    from s - 15 to s + 15 for the altitude, and holds the 30 turns from s - 15 to s + 14."""
    turns = sliding_window_view(turn_rate(x, y), WINDOW)  # one row of 30 turns per second
    n = len(x) - SHORTEST
    turns = turns[:n]

    straight = straight_count(turns) >= STRAIGHT_SHARE * WINDOW
    start = TURN_STEP
    rising = z[start + WINDOW:start + WINDOW + n] > z[start:start + n]
    one_way = same_side_count(turns) >= ONE_WAY_SHARE * STRONGEST
    return straight, rising, one_way


def to_symbol(straight, rising, one_way):
    """The three answers as one number: 4 * straight + 2 * rising + one_way."""
    return (4 * straight + 2 * rising + 1 * one_way).astype(np.uint8)


def flight_symbols(t, x, y, z):
    """The seconds of a flight that have a symbol, and their symbols."""
    seconds, x, y, z = on_every_second(t, x, y, z)
    if len(seconds) <= SHORTEST:
        return seconds[:0], np.zeros(0, np.uint8)
    symbols = to_symbol(*three_variables(x, y, z))
    return seconds[FIRST:FIRST + len(symbols)], symbols


def symbols_of_part(job):
    """Write the symbols of the study flights of one file of cleaned fixes."""
    path, study = job
    fixes = pd.read_parquet(path, columns=["flight_id", "t", "x", "y", "z"])
    fixes = fixes[fixes["flight_id"].isin(study)]
    rows = []
    for flight_id, f in fixes.groupby("flight_id", sort=False):
        t, symbols = flight_symbols(*(f[c].to_numpy(float) for c in ["t", "x", "y", "z"]))
        if len(symbols) > 0:  # a flight too short for one window is left out
            rows.append(pd.DataFrame({"flight_id": flight_id, "t": t.astype(np.int32), "symbol": symbols}))
    if rows:
        pd.concat(rows).to_parquet(OUT / "symbols" / path.name, index=False, compression="zstd")


def read_symbols(path):
    """The flights of one file of symbols, one at a time: flight_id, its first second, its symbols."""
    table = pd.read_parquet(path)
    flight_id, t, symbol = (table[c].to_numpy() for c in ["flight_id", "t", "symbol"])
    starts = np.r_[0, np.flatnonzero(np.diff(flight_id)) + 1]
    ends = np.r_[starts[1:], len(flight_id)]
    for a, b in zip(starts, ends):
        yield flight_id[a], t[a], symbol[a:b]


def main():
    (OUT / "symbols").mkdir(parents=True, exist_ok=True)
    study = set(study_flights(pd.read_parquet(CLEAN / "flights.parquet"))["flight_id"])
    jobs = [(path, study) for path in sorted((CLEAN / "fixes").glob("part-*.parquet"))]
    with Pool(8) as pool:
        for done, _ in enumerate(pool.imap_unordered(symbols_of_part, jobs), 1):
            if done % 20 == 0:
                print(f"{done}/{len(jobs)} files", flush=True)


if __name__ == "__main__":
    main()
