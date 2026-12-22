"""Tell the flights that go away from the takeoff from those that come back to it.

For every cleaned flight, with the distances in the (x, y) plane:

  rho = distance from the takeoff to the landing / distance from the takeoff to the farthest point of the flight

The takeoff and the landing are the first and the last cleaned fix. rho is 0 when the flight ends where it started and 1 when it
ends at its farthest point. A flight is "open" if rho > 0.8, "closed" if rho < 0.2, else "between".

Output in /Volumes/SSD_DATA/xc-motion/opening/:
  flights.parquet  one row per cleaned flight: flight_id, landing (m, distance from the takeoff to the landing),
                   farthest (m, distance from the takeoff to the farthest point), rho, opening

Run: uv run python -m src.opening.opening --workers 6   (about 1 min)
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

FIXES = Path("/Volumes/SSD_DATA/xc-motion/clean/fixes")
OUT = Path("/Volumes/SSD_DATA/xc-motion/opening")

OPEN = 0.8
"""an open flight has a larger rho"""
CLOSED = 0.2
"""a closed flight has a smaller rho"""


def distances(x, y):
    """Distance from the first fix to the last one, and to the farthest one."""
    d = np.hypot(x - x[0], y - y[0])
    return d[-1], d.max()


def opening(rho):
    return "open" if rho > OPEN else "closed" if rho < CLOSED else "between"


def open_or_closed(path):
    """One row per flight of one file of cleaned fixes."""
    fixes = pd.read_parquet(path, columns=["flight_id", "x", "y"])
    rows = []
    for flight_id, f in fixes.groupby("flight_id"):
        landing, farthest = distances(f["x"].to_numpy(float), f["y"].to_numpy(float))
        rho = landing / farthest
        rows.append({"flight_id": flight_id, "landing": landing, "farthest": farthest, "rho": rho, "opening": opening(rho)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with Pool(args.workers) as pool:
        for part in pool.imap_unordered(open_or_closed, sorted(FIXES.glob("part-*.parquet"))):
            rows.extend(part)
    flights = pd.DataFrame(rows).sort_values("flight_id", ignore_index=True)
    assert flights["rho"].notna().all()
    flights.to_parquet(OUT / "flights.parquet")
    print(flights["opening"].value_counts().to_string())


if __name__ == "__main__":
    main()
