"""Check of the labels: how much do they change with the vote, and how much do they agree with Vilpellet's?

Every study flight is labelled as in src/phases/label.py (the rule, then a majority vote), with a vote of 15, 30 and
45 s on each side. Then:
  A  votes 15 and 45 against 30, on all the flights;
  B  our three votes against Vilpellet's labels (the viewer's phase_segments.parquet), on the flights both label,
     counting only the seconds both label.
For every labelling alone: phases per hour, share of the time in each phase, median duration of each phase (the first
and the last phase of a flight are cut by its ends: they count in the phases per hour and not in the durations).

Clocks. Vilpellet's flight ids are the same as ours, but his t is not our t. His t = 0 is ground_phase_start_s seconds
after the first valid fix of the raw file (flights_meta.parquet); ours is the first kept fix of the cleaning, which
is start_utc_s of clean/flights.parquet (a time of day) and can be later than the first valid fix. So, with
first = time of day of the first valid B record of the raw file,
  t_his = t_ours + (start_utc_s - first) - ground_phase_start_s.
This was checked on 232 flights by matching the two sets of fixes (vertical speed and speed over the ground, cross-
correlation): the shift is the same to the second for 98% of the flights, and the others are those where the matching
itself fails. A flight without ground_phase_start_s in his table is left out.

Input: the symbols of src/phases/variables.py, clean/flights.parquet and the raw IGC files (their
first B record), and Vilpellet's flights_meta.parquet and segmentation/vilpellet/phase_segments.parquet under
/Volumes/SSD_DATA/xc-viewer-data/paragliders/ (read only).
Output: /Volumes/SSD_DATA/xc-motion/phases/compare.json, with
  votes, reference_vote                 the votes (s) and the one the others are compared with
  all_flights                           flights, seconds, hours: the flights with symbols
    symbol_seconds                      seconds with each symbol, 0 to 7
    agreement["15_vs_30"], ["45_vs_30"] same (share of seconds with the same phase, pooled over all seconds),
                                        flight_median and flight_p10 (of the share of each flight),
                                        confusion_seconds (rows: vote 30, columns: the other vote; order climb, search,
                                        transition)
    labelling["vote_15"], ...           phases_per_hour, share, median_duration_s: for "all" phases or for each phase
  vilpellet                             common_flights, common_seconds: flights and seconds labelled by both
    alignment                           his_flights (labelled by him and with symbols), with_clock (the ones with a
                                        ground_phase_start_s), lag_equals_minus_ground_start (share of those whose
                                        lag is exactly -ground_phase_start_s, the simple guess), lag_quantiles (s)
    agreement["15"], ["30"], ["45"]     same, flight_median, flight_p10, confusion_seconds (rows: Vilpellet, columns: ours)
    labelling["vote_15"], ..., ["vilpellet"]  as above, on the seconds both label
    example_flight                      flight_id and same for each vote, for the flight of the figures of methods_pdfs

Run: ../xc-lab/common/memguard.sh 8 uv run python -m src.phases.compare
"""
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.clean.clean import OUT as CLEAN
from src.phases.label import PHASES, VOTE, majority, rule, runs
from src.phases.variables import OUT, read_symbols

HIS_VOTE = 45
"""s on each side, about the vote of Vilpellet's code (45 s before and 44 after)"""
VOTES = (15, VOTE, HIS_VOTE)
"""s, the votes compared; the middle one is the reference of A"""
VIEWER = Path("/Volumes/SSD_DATA/xc-viewer-data/paragliders/derived")
"""flights_meta.parquet and segmentation/vilpellet/phase_segments.parquet: the phases of Vilpellet's model, rewritten from his
code and applied to our flights with his own parameters, not trained again"""
RAW = Path("/Volumes/SSD_DATA/xc-viewer-data/paragliders/raw/igc")
"""the raw IGC files, in <season>/<date>_<flight_id>.igc"""
EXAMPLE = 20297429
"""the flight of the figures of methods_pdfs/phase_labelling, whose labels by Vilpellet are in xc-lab"""
WORKERS = 6
"""processes: each takes about 1 GB"""

_cache = {}  # per process: what is read once


# ---- metrics: paths are arrays of 0, 1, 2 (climb, search, transition) and -1 for "no label" -------------------

def confusion(a, b):
    """Seconds in each pair of phases, as a 3 x 3 table: rows the phase in a, columns the phase in b. Only the seconds
    labelled in both count."""
    both = (a >= 0) & (b >= 0)
    return np.bincount(3 * a[both] + b[both], minlength=9).reshape(3, 3)


def run_table(path):
    """One row per phase of a path cut to its first and last labelled second: phase, duration (s) and `inside`, False
    for the first and the last phase (cut by the ends, so left out of the durations)."""
    labelled = np.flatnonzero(path >= 0)
    first, last, phase = runs(path[labelled[0]:labelled[-1] + 1])
    inside = np.ones(len(phase), bool)
    inside[[0, -1]] = False
    keep = phase >= 0
    return pd.DataFrame({"phase": phase[keep], "duration": (last - first + 1)[keep].astype(np.int32),
                         "inside": inside[keep]})


def describe(table):
    """Phases per hour, share of the time and median duration (s) of a labelling, from its run tables."""
    by_phase = table.groupby("phase")
    seconds = by_phase["duration"].sum().reindex(range(3), fill_value=0).to_numpy()
    count = by_phase.size().reindex(range(3), fill_value=0).to_numpy()
    median = table[table["inside"]].groupby("phase")["duration"].median().reindex(range(3)).to_numpy()
    hours = seconds.sum() / 3600
    return {"phases_per_hour": dict(zip(["all"] + PHASES, [count.sum() / hours] + list(count / hours))),
            "share": dict(zip(PHASES, seconds / seconds.sum())), "median_duration_s": dict(zip(PHASES, median))}


def shares(rows):
    """Share of the seconds with the same phase in each row of (flight, the 9 numbers of a confusion table)."""
    counts = rows[:, 1:].reshape(-1, 3, 3)
    return np.trace(counts, axis1=1, axis2=2) / counts.sum(axis=(1, 2))


def describe_agreement(rows):
    """Agreement pooled over all seconds, agreement per flight (median and 10th percentile) and the confusion table."""
    counts = rows[:, 1:].reshape(-1, 3, 3).sum(axis=0)
    return {"same": np.trace(counts) / counts.sum(), "flight_median": float(np.median(shares(rows))),
            "flight_p10": float(np.percentile(shares(rows), 10)), "confusion_seconds": counts.tolist()}


# ---- Vilpellet's labels and their clock -------------------------------------------------------------------------------------------------

def his_runs():
    """Vilpellet's phases, sorted by flight: flight (int), phase (0, 1, 2), t_start, t_end (his clock, included)."""
    if "runs" not in _cache:
        table = pq.read_table(VIEWER / "segmentation/vilpellet/phase_segments.parquet",
                              columns=["flight_id", "phase", "t_start", "t_end"])
        flight = pc.cast(table["flight_id"], pa.int64()).to_numpy()
        phase = pc.index_in(table["phase"], value_set=pa.array(PHASES)).to_numpy().astype(np.int8)
        order = np.argsort(flight, kind="stable")
        _cache["runs"] = (flight[order], phase[order], np.rint(table["t_start"].to_numpy())[order].astype(np.int64),
                          np.rint(table["t_end"].to_numpy())[order].astype(np.int64))
    return _cache["runs"]


def first_fix_time(path):
    """Time of day (s) of the first valid B record of an IGC file (the same test as src/clean/clean.py read_b)."""
    with open(path, "rb") as f:
        for line in f:
            if line[:1] == b"B" and len(line) >= 35 and line[24:25] == b"A":
                try:
                    return int(line[1:3]) * 3600 + int(line[3:5]) * 60 + int(line[5:7])
                except ValueError:
                    pass
    return None


def lag_of(flight):
    """lag, with t_his = t_ours + lag, and -ground_phase_start_s, the simple guess, for one flight; None if the clock
    of the flight is not known."""
    if "ground" not in _cache:
        meta = pd.read_parquet(VIEWER / "flights_meta.parquet", columns=["flight_id", "ground_phase_start_s"])
        _cache["ground"] = pd.Series(meta["ground_phase_start_s"].to_numpy(), index=meta["flight_id"].astype(int))
        flights = pd.read_parquet(CLEAN / "flights.parquet", columns=["flight_id", "season", "date", "start_utc_s"])
        _cache["ours"] = flights.set_index("flight_id")
    ground = _cache["ground"].get(flight, np.nan)
    if np.isnan(ground):
        return None
    row = _cache["ours"].loc[flight]
    first = first_fix_time(RAW / row["season"] / f"{row['date']}_{flight}.igc")
    if first is None:
        return None
    return int(row["start_utc_s"] - first - ground), -ground


def his_path(flight, lag, t0, n):
    """Vilpellet's phase at each of the n seconds t0, t0 + 1, ... of our clock (-1 where he has none)."""
    flights, phase, t_start, t_end = his_runs()
    path = np.full(n, -1, np.int8)
    for i in range(np.searchsorted(flights, flight), np.searchsorted(flights, flight, side="right")):
        a, b = t_start[i] - lag - t0, t_end[i] - lag - t0  # his seconds on our clock, relative to t0
        path[max(a, 0):max(b + 1, 0)] = phase[i]
    return path


# ---- one file of flights ----------------------------------------------------------------------------------------

def compare_part(part):
    """For the flights of one file of symbols, four things. The first two by labelling: ("A", vote) for all the flights,
    ("B", vote) and ("B", "vilpellet") for the flights he labels, on the seconds both label.
    runs: the run_table of the paths. confusions: one row per flight, (flight, the 9 numbers of confusion(reference,
    path)), the reference being vote 30 in A and Vilpellet in B. lags: flight, lag, minus ground_phase_start_s. Then the
    seconds with each symbol."""
    his_flights = set(his_runs()[0].tolist())
    runs_of, confusions, lags, symbol_seconds = defaultdict(list), defaultdict(list), [], np.zeros(8, int)
    for flight, t0, symbols in read_symbols(part):
        symbol_seconds += np.bincount(symbols, minlength=8)
        before = rule(symbols)
        paths = {vote: majority(before, vote).astype(np.int8) for vote in VOTES}
        for vote in VOTES:
            runs_of["A", vote].append(run_table(paths[vote]))
            if vote != VOTE:
                confusions["A", vote].append([flight, *confusion(paths[VOTE], paths[vote]).ravel()])
        if int(flight) not in his_flights:
            continue
        clock = lag_of(int(flight))
        lags.append((int(flight), *(clock or (np.nan, np.nan))))
        if clock is None:
            continue
        his_labels = his_path(flight, clock[0], t0, len(symbols))
        both = his_labels >= 0
        if not both.any():
            continue
        runs_of["B", "vilpellet"].append(run_table(his_labels))
        for vote in VOTES:
            ours = np.where(both, paths[vote], -1).astype(np.int8)
            runs_of["B", vote].append(run_table(ours))
            confusions["B", vote].append([flight, *confusion(his_labels, ours).ravel()])
    return ({key: pd.concat(tables) for key, tables in runs_of.items()}, {key: np.array(r) for key, r in confusions.items()},
            pd.DataFrame(lags, columns=["flight", "lag", "guess"]), symbol_seconds)


def main():
    parts = sorted((OUT / "symbols").glob("part-*.parquet"))
    with Pool(WORKERS) as pool:
        results = pool.map(compare_part, parts, chunksize=1)

    tables, rows = defaultdict(list), defaultdict(list)
    for part_runs, part_confusions, _, _ in results:
        for key, table in part_runs.items():
            tables[key].append(table)
        for key, r in part_confusions.items():
            rows[key].append(r)
    lags = pd.concat([r[2] for r in results])
    symbol_seconds = sum(r[3] for r in results)
    tables = {key: pd.concat(t) for key, t in tables.items()}
    rows = {key: np.vstack(r) for key, r in rows.items()}
    del results

    seconds = int(tables["A", VOTE]["duration"].sum())
    others = [v for v in VOTES if v != VOTE]
    compare = {
        "votes": list(VOTES), "reference_vote": VOTE,
        "all_flights": {
            "flights": len(rows["A", others[0]]), "seconds": seconds, "hours": seconds / 3600,
            "symbol_seconds": symbol_seconds.tolist(),
            "agreement": {f"{v}_vs_{VOTE}": describe_agreement(rows["A", v]) for v in others},
            "labelling": {f"vote_{v}": describe(tables["A", v]) for v in VOTES}}}

    lagged = lags.dropna()
    example = rows["B", VOTE][:, 0] == EXAMPLE
    compare["vilpellet"] = {
        "common_flights": len(rows["B", VOTE]), "common_seconds": int(rows["B", VOTE][:, 1:].sum()),
        "alignment": {
            "his_flights": len(lags), "with_clock": len(lagged),
            "lag_equals_minus_ground_start": float((lagged["lag"] == lagged["guess"]).mean()),
            "lag_quantiles": {str(q): float(lagged["lag"].quantile(q)) for q in [0.01, 0.1, 0.5, 0.9, 0.99]}},
        "agreement": {str(v): describe_agreement(rows["B", v]) for v in VOTES},
        "labelling": {**{f"vote_{v}": describe(tables["B", v]) for v in VOTES}, "vilpellet": describe(tables["B", "vilpellet"])},
        "example_flight": {"flight_id": EXAMPLE, **{str(v): float(shares(rows["B", v][example])[0]) for v in VOTES}}
                          if example.any() else None}
    (OUT / "compare.json").write_text(json.dumps(compare, indent=1))
    print(json.dumps(compare["vilpellet"]["alignment"], indent=1))
    print({k: v["same"] for k, v in compare["all_flights"]["agreement"].items()})
    print({k: v["same"] for k, v in compare["vilpellet"]["agreement"].items()}, compare["vilpellet"]["example_flight"])


if __name__ == "__main__":
    main()
