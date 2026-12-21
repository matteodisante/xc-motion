"""Check of the labels: how much do they change with the vote, and how much do they agree with Vilpellet's?

Every study flight is labelled as in src/phases/label.py (best_path, then a majority vote), with a vote of 15, 30 and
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

Input: the symbols and model of src/phases/variables.py and train.py, clean/flights.parquet and the raw IGC files (their
first B record), and Vilpellet's flights_meta.parquet and segmentation/vilpellet/phase_segments.parquet under
/Volumes/SSD_DATA/xc-viewer-data/paragliders/ (read only).
Output: /Volumes/SSD_DATA/xc-motion/phases/compare.json, with
  votes, reference_vote                 the votes (s) and the one the others are compared with
  all_flights                           flights, seconds, hours: the flights with symbols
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
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.clean.clean import OUT as CLEAN
from src.phases.hmm import best_path
from src.phases.label import VOTE, majority, runs
from src.phases.train import PHASES
from src.phases.variables import OUT, read_symbols

VOTES = (15, VOTE, 45)
"""s, the votes compared; the middle one is the reference of A"""
VIEWER = Path("/Volumes/SSD_DATA/xc-viewer-data/paragliders/derived")
"""Vilpellet's data: flights_meta.parquet and segmentation/vilpellet/phase_segments.parquet"""
RAW = Path("/Volumes/SSD_DATA/xc-viewer-data/paragliders/raw/igc")
"""the raw IGC files, in <season>/<date>_<flight_id>.igc"""
EXAMPLE = 20297429
"""the flight of the figures of methods_pdfs/phase_labelling, whose labels by Vilpellet are in xc-lab"""
WORKERS = 6
"""processes: each takes about 1 GB"""
LONGEST = 40000
"""s, durations from here on go into one bin of the histograms"""

_cache = {}  # per process: what is read once


# ---- metrics: paths are arrays of 0, 1, 2 (climb, search, transition) and -1 for "no label" -------------------

def agreement(a, b):
    """Seconds with the same phase and seconds labelled by both, of two paths of equal length."""
    both = (a >= 0) & (b >= 0)
    return int(np.sum(a[both] == b[both])), int(both.sum())


def confusion(a, b):
    """Seconds in each pair of phases, as a 3 x 3 table: rows the phase in a, columns the phase in b."""
    both = (a >= 0) & (b >= 0)
    return np.bincount(3 * a[both] + b[both], minlength=9).reshape(3, 3)


def phase_stats(path):
    """Seconds, number of phases and histogram of the durations of a path, for each phase; the path is cut to the
    first and last second with a label. The first and the last phase are left out of the histogram."""
    seconds = np.zeros(3, np.int64)
    count = np.zeros(3, np.int64)
    hist = np.zeros((3, LONGEST), np.int64)
    labelled = np.flatnonzero(path >= 0)
    if len(labelled) == 0:
        return seconds, count, hist
    path = path[labelled[0]:labelled[-1] + 1]
    first, last, phase = runs(path)
    keep = phase >= 0
    for k in range(3):
        seconds[k] = np.sum(path == k)
        count[k] = np.sum(phase == k)
    inside = keep.copy()
    inside[[0, -1]] = False
    for k in range(3):
        duration = (last - first + 1)[inside & (phase == k)]
        hist[k] = np.bincount(np.minimum(duration, LONGEST - 1), minlength=LONGEST)
    return seconds, count, hist


def median_from_histogram(hist):
    """Median of the values (0, 1, 2, ...) that occur hist[0], hist[1], ... times; nan with no value."""
    n = hist.sum()
    if n == 0:
        return float("nan")
    so_far = np.cumsum(hist)
    low, high = np.searchsorted(so_far, [(n - 1) // 2 + 1, n // 2 + 1])
    return (low + high) / 2


def describe(seconds, count, hist):
    """Phases per hour, share of the time and median duration (s) of the summed stats of a labelling."""
    hours = seconds.sum() / 3600
    names = ["all"] + PHASES
    return {
        "phases_per_hour": dict(zip(names, [count.sum() / hours] + list(count / hours))),
        "share": dict(zip(PHASES, seconds / seconds.sum())),
        "median_duration_s": dict(zip(PHASES, [median_from_histogram(h) for h in hist])),
    }


def describe_agreement(same, total, confusion_seconds, per_flight):
    """Pooled agreement, agreement per flight (median and 10th percentile) and the confusion table."""
    return {"same": same / total, "flight_median": float(np.median(per_flight)),
            "flight_p10": float(np.percentile(per_flight, 10)), "confusion_seconds": confusion_seconds.tolist()}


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

def compare_part(job):
    """Everything to sum over the flights of one file of symbols (see main)."""
    part, model = job
    flights = list(read_symbols(part))
    paths = {}
    for flight, t0, symbols in flights:
        best = best_path(symbols, *model)
        paths[flight] = {vote: majority(best, vote).astype(np.int8) for vote in VOTES}

    result = {"flights": len(flights), "A_stats": {v: [np.zeros(3, np.int64), np.zeros(3, np.int64),
                                                        np.zeros((3, LONGEST), np.int64)] for v in VOTES},
              "A_confusion": {v: np.zeros((3, 3), np.int64) for v in VOTES if v != VOTE},
              "A_same": {v: 0 for v in VOTES if v != VOTE}, "A_total": 0,
              "A_flight": {v: [] for v in VOTES if v != VOTE}}
    for flight, t0, symbols in flights:
        reference = paths[flight][VOTE]
        result["A_total"] += len(reference)
        for vote in VOTES:
            for total, new in zip(result["A_stats"][vote], phase_stats(paths[flight][vote])):
                total += new
            if vote != VOTE:
                same, n = agreement(reference, paths[flight][vote])
                result["A_same"][vote] += same
                result["A_confusion"][vote] += confusion(reference, paths[flight][vote])
                result["A_flight"][vote].append(same / n)

    # B: the flights Vilpellet labels
    in_part = np.array([f for f, _, _ in flights])
    his = set(np.intersect1d(in_part, his_runs()[0]))
    result["B_flights"] = len(his)
    result["B_lag"] = []  # flight, lag, minus ground_phase_start_s
    result["B_stats"] = {k: [np.zeros(3, np.int64), np.zeros(3, np.int64), np.zeros((3, LONGEST), np.int64)]
                         for k in list(VOTES) + ["vilpellet"]}
    result["B_confusion"] = {v: np.zeros((3, 3), np.int64) for v in VOTES}
    result["B_same"], result["B_total"] = {v: 0 for v in VOTES}, 0
    result["B_flight"] = {v: [] for v in VOTES}
    result["B_flight_ids"] = []
    if len(his) == 0:
        return result
    for flight, t0, symbols in flights:
        if flight not in his:
            continue
        clock = lag_of(int(flight))
        result["B_lag"].append((int(flight), *(clock or (np.nan, np.nan))))
        if clock is None:
            continue
        lag = clock[0]
        his_labels = his_path(flight, lag, t0, len(symbols))
        both = his_labels >= 0
        if not both.any():
            continue
        result["B_flight_ids"].append(int(flight))
        result["B_total"] += int(both.sum())
        for k, new in zip(result["B_stats"]["vilpellet"], phase_stats(his_labels)):
            k += new
        for vote in VOTES:
            ours_labels = np.where(both, paths[flight][vote], -1).astype(np.int8)
            same, n = agreement(his_labels, ours_labels)
            result["B_same"][vote] += same
            result["B_confusion"][vote] += confusion(his_labels, ours_labels)
            result["B_flight"][vote].append(same / n)
            for k, new in zip(result["B_stats"][vote], phase_stats(ours_labels)):
                k += new
    return result


def main():
    record = json.loads((OUT / "model.json").read_text())
    model = tuple(np.array(record[name]) for name in ["start", "move", "emit"])
    parts = sorted((OUT / "symbols").glob("part-*.parquet"))
    with Pool(WORKERS) as pool:
        results = pool.map(compare_part, [(part, model) for part in parts], chunksize=1)

    def stats(key, vote):
        return [sum(r[key][vote][i] for r in results) for i in range(3)]

    others = [v for v in VOTES if v != VOTE]
    all_seconds = sum(r["A_total"] for r in results)
    a_stats = {v: stats("A_stats", v) for v in VOTES}
    compare = {
        "votes": list(VOTES), "reference_vote": VOTE,
        "all_flights": {
            "flights": sum(r["flights"] for r in results), "seconds": int(all_seconds),
            "hours": all_seconds / 3600,
            "agreement": {f"{v}_vs_{VOTE}": describe_agreement(
                sum(r["A_same"][v] for r in results), all_seconds, sum(r["A_confusion"][v] for r in results),
                np.concatenate([r["A_flight"][v] for r in results])) for v in others},
            "labelling": {f"vote_{v}": describe(*a_stats[v]) for v in VOTES}}}

    lags = pd.DataFrame([row for r in results for row in r["B_lag"]], columns=["flight", "lag", "guess"]).dropna()
    b_seconds = sum(r["B_total"] for r in results)
    b_stats = {k: stats("B_stats", k) for k in list(VOTES) + ["vilpellet"]}
    ids = np.concatenate([r["B_flight_ids"] for r in results]).astype(int)
    example = np.flatnonzero(ids == EXAMPLE)
    compare["vilpellet"] = {
        "common_flights": len(ids), "common_seconds": int(b_seconds),
        "alignment": {
            "his_flights": sum(r["B_flights"] for r in results), "with_clock": len(lags),
            "lag_equals_minus_ground_start": float((lags["lag"] == lags["guess"]).mean()),
            "lag_quantiles": {str(q): float(lags["lag"].quantile(q)) for q in [0.01, 0.1, 0.5, 0.9, 0.99]}},
        "agreement": {str(v): describe_agreement(
            sum(r["B_same"][v] for r in results), b_seconds, sum(r["B_confusion"][v] for r in results),
            np.concatenate([r["B_flight"][v] for r in results])) for v in VOTES},
        "labelling": {**{f"vote_{v}": describe(*b_stats[v]) for v in VOTES}, "vilpellet": describe(*b_stats["vilpellet"])},
        "example_flight": {"flight_id": EXAMPLE, **{str(v): float(np.concatenate([r["B_flight"][v] for r in results])[example[0]])
                                                     for v in VOTES}} if len(example) else None}
    (OUT / "compare.json").write_text(json.dumps(compare, indent=1))
    print(json.dumps(compare["vilpellet"]["alignment"], indent=1))
    print({k: v["same"] for k, v in compare["all_flights"]["agreement"].items()})
    print({k: v["same"] for k, v in compare["vilpellet"]["agreement"].items()}, compare["vilpellet"]["example_flight"])


if __name__ == "__main__":
    main()
