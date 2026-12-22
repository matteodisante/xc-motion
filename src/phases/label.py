"""Step 2 of the phases: cut every study flight into phases.

At each second a fixed rule turns the three answers of src/phases/variables.py into a phase:
  climb       rising and one way
  transition  straight, and not climb
  search      all the rest
Then a majority vote removes most of the short flickers, and each phase becomes one row.

A hidden Markov model like Vilpellet's, trained on the same flights, gives the same phases (src/phases/hmm/).

Input: the symbols of src/phases/variables.py.
Output: /Volumes/SSD_DATA/xc-motion/phases/phases.parquet, one row per phase, in order of time in each flight:
  flight_id, phase (climb, search or transition), t_start, t_end: its first and last second, both included, on the same
  clock as t in clean/fixes. The fixes of a phase are those with t_start <= t <= t_end; it lasts t_end - t_start + 1 s.
  The phases of a flight follow each other with no hole. The first and the last one are cut by the ends of the flight:
  leave them out when measuring how long a phase lasts.

Run: ../xc-lab/common/memguard.sh 8 uv run python -m src.phases.label
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from src.phases.variables import OUT, read_symbols

PHASES = ["climb", "search", "transition"]
"""a phase is stored as its place in this list: 0, 1, 2"""

VOTE = 30
"""s, the majority vote looks this far on each side: the length of the window of a symbol, below which a phase cannot be
told from a flicker (Vilpellet's code has 45). Most phases shorter than this lose the vote, but not all."""


def rule(symbols):
    """The phase of each second from its symbol."""
    straight, rising, one_way = symbols // 4 == 1, symbols // 2 % 2 == 1, symbols % 2 == 1
    phase = np.full(len(symbols), PHASES.index("search"))
    phase[straight] = PHASES.index("transition")
    phase[rising & one_way] = PHASES.index("climb")
    return phase


def majority(path, vote=VOTE):
    """Each second takes the most frequent phase from `vote` seconds before to `vote` seconds
    after it (fewer at the ends of the flight). A tie goes to the first phase in the order of PHASES."""
    n = len(path)
    first = np.maximum(np.arange(n) - vote, 0)
    last = np.minimum(np.arange(n) + vote + 1, n)  # not included
    votes = []
    for phase in range(len(PHASES)):
        so_far = np.r_[0, np.cumsum(path == phase)]  # so_far[k]: seconds in this phase among the first k
        votes.append(so_far[last] - so_far[first])
    return np.argmax(votes, axis=0)


def runs(path):
    """First and last index (included) and phase of every stretch of equal phases."""
    changes = np.flatnonzero(np.diff(path)) + 1
    first = np.r_[0, changes]
    last = np.r_[changes, len(path)] - 1
    return first, last, path[first]


def phases_of_part(path):
    """The rows of phases.parquet for the flights of one file of symbols."""
    rows = []
    for flight_id, t0, symbols in read_symbols(path):
        first, last, phase = runs(majority(rule(symbols)))
        rows.append(pd.DataFrame({"flight_id": flight_id, "phase": np.array(PHASES)[phase],
                                  "t_start": (t0 + first).astype(np.int32), "t_end": (t0 + last).astype(np.int32)}))
    return pd.concat(rows)


def main():
    paths = sorted((OUT / "symbols").glob("part-*.parquet"))
    with Pool(8) as pool:
        parts = pool.map(phases_of_part, paths, chunksize=1)
    phases = pd.concat(parts, ignore_index=True)
    phases.to_parquet(OUT / "phases.parquet", compression="zstd")
    print(f"{phases['flight_id'].nunique()} flights, {len(phases)} phases")
    print(phases["phase"].value_counts().to_string())


if __name__ == "__main__":
    main()
