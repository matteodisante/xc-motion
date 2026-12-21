"""Clean the raw IGC files of the paraglider flights.

First the flights that take off in mainland France: the catalogue column `dept` is the take-off department
(a country name or 974 abroad) and we keep 01 to 95 without Corsica (20, 2A, 2B).

Then, in each flight, the fixes, in this order:
  1. read the B records; drop invalid fixes (flag V) and malformed lines;
  2. time in seconds (UTC time of day); drop every fix not later than the last kept one;
  3. positions in Lambert-93 metres (x, y), needed by the next two steps; altitude from GPS (z) and from
     pressure (zb, empty when the file has no pressure altitude);
  4. drop GPS jumps: a fix more than 50 m/s away from the last kept fix;
  5. cut the ground at both ends: keep from the first to the last 20-s window that moves faster than 2 m/s.
Missing seconds stay missing.

Last, the flights to study (motion, phases, terrain, groups), judged on their cleaned fixes: logged at 1 Hz and
with no gap longer than 10 s. They are not a separate file: study_flights() picks them from flights.parquet.

The other cleaned flights only count as possible neighbours, when we ask whether a pilot flew alone. For this
the flights that take off outside mainland France are cleaned too, with the same steps, into files of their own.

Output in /Volumes/SSD_DATA/xc-motion/clean/:
  fixes/part-NNNNN.parquet  flight_id, t (s from the first kept fix), x, y (m, absolute Lambert-93),
                            z (GPS altitude, m), zb (pressure altitude, m, NaN when the file has none)
  flights.parquet           one row per raw file: flight_id, season, n_b (B records), n_valid, n_ordered,
                            median_dt, n_no_jumps, n_kept, max_gap (longest time between two kept fixes, s),
                            date, start_utc_s, duration_s, baro_zero, verdict (counts are missing past the
                            filter a file fails).
                            The UTC time of a fix is date + start_utc_s + t (start_utc_s = seconds from
                            midnight UTC of the first kept fix; date from the file name).
  fixes_abroad/, flights_abroad.parquet  the same for the flights that take off outside mainland France

Run: uv run python -m src.clean.clean --workers 8 > /Volumes/SSD_DATA/xc-motion/clean/run.log 2>&1
     (--only abroad or --only france for one of the two sets)
"""
import argparse
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import Transformer

RAW = Path("/Volumes/SSD_DISANTE/paragliders/ffvl_cfd_igc/raw/igc")
CATALOG = Path("/Volumes/SSD_DISANTE/paragliders/ffvl_cfd_igc/catalog/catalog.csv")
OUT = Path("/Volumes/SSD_DATA/xc-motion/clean")

MAX_SPEED = 50.0
"""m/s, faster than any paraglider over the ground"""
GROUND_WINDOW = 20
"""s, the window that cuts the ground at both ends of a flight"""
GROUND_SPEED = 2.0
"""m/s, a window slower than this over the ground is still on the ground"""
ONE_HZ = 0.9
"""a flight is logged at 1 Hz if it has at least this share of its seconds"""
MAX_GAP = 10
"""s, longest gap between two kept fixes in a flight to study"""
CHUNK = 500
"""flights per output file"""

TO_L93 = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)


def in_france(dept):
    """True for a department of mainland France: 01 to 95 without 20 (Corsica, today 2A and 2B)."""
    d = str(dept).strip()
    return len(d) == 2 and d.isdigit() and 1 <= int(d) <= 95 and d != "20"


def read_b(path):
    """Step 1: time of day (s), lat, lon (deg), GPS and pressure altitude (m) of the valid B records,
    the number of B records, and whether the pressure altitude is zero in every valid fix."""
    t, lat, lon, z, zb = [], [], [], [], []
    n_b = 0
    baro_zero = True
    with open(path, "rb") as f:
        for raw in f:
            if raw[:1] != b"B":
                continue
            n_b += 1
            if len(raw) < 35:
                continue
            s = raw.decode("ascii", "replace")
            if s[24] != "A":
                continue
            try:
                tt = int(s[1:3]) * 3600 + int(s[3:5]) * 60 + int(s[5:7])
                la = int(s[7:9]) + int(s[9:14]) / 60000
                lo = int(s[15:18]) + int(s[18:23]) / 60000
                zz = int(s[30:35])
                pz = int(s[25:30])
            except ValueError:
                continue
            if s[14] == "S":
                la = -la
            if s[23] == "W":
                lo = -lo
            if pz != 0:
                baro_zero = False
            t.append(tt)
            lat.append(la)
            lon.append(lo)
            z.append(zz)
            zb.append(pz)
    return (np.array(t, float), np.array(lat), np.array(lon), np.array(z, float), np.array(zb, float),
            n_b, baro_zero)


def order_time(t):
    """Step 2: the indices of the fixes later than the last kept one.

    Times are UTC time of day; no flight in France crosses midnight UTC (1 or 2 a.m. local time).
    Far abroad some do and lose their end, but they are never near a flight in France."""
    keep = []
    last = -1.0
    for i in range(len(t)):
        if t[i] > last:
            keep.append(i)
            last = t[i]
    return np.array(keep, int)


def drop_jumps(t, x, y):
    """Step 4: indices of the fixes reachable from the last kept fix at most at MAX_SPEED."""
    keep = [0]
    for i in range(1, len(t)):
        j = keep[-1]
        if math.hypot(x[i] - x[j], y[i] - y[j]) <= MAX_SPEED * (t[i] - t[j]):
            keep.append(i)
    return np.array(keep, int)


def cut_ground(t, x, y):
    """Step 5: first and last index (included) of the flying part, or None if it never moves."""
    first = None
    last = None
    j = 0
    for i in range(len(t)):
        while t[i] - t[j] > GROUND_WINDOW:
            j += 1
        if t[i] - t[j] < GROUND_WINDOW / 2:
            continue
        if math.hypot(x[i] - x[j], y[i] - y[j]) > GROUND_SPEED * (t[i] - t[j]):
            if first is None:
                first = j
            last = i
    if first is None:
        return None
    return first, last


def clean_flight(path):
    """The cleaned fixes of one file (None if dropped) and its row of counts."""
    row = {"flight_id": int(path.stem.split("_")[-1]), "season": path.parent.name}
    t, lat, lon, z, zb, n_b, baro_zero = read_b(path)
    if baro_zero:
        zb[:] = np.nan
    row["n_b"] = n_b
    row["n_valid"] = len(t)
    row["baro_zero"] = baro_zero
    k = order_time(t)
    t, lat, lon, z, zb = t[k], lat[k], lon[k], z[k], zb[k]
    row["n_ordered"] = len(t)
    if len(t) < 2:
        row["verdict"] = "no fixes"
        return None, row
    dt = np.diff(t)
    row["median_dt"] = float(np.median(dt))
    x, y = TO_L93.transform(lon, lat)
    k = drop_jumps(t, x, y)
    t, x, y, z, zb = t[k], x[k], y[k], z[k], zb[k]
    row["n_no_jumps"] = len(t)
    ends = cut_ground(t, x, y)
    if ends is None:
        row["verdict"] = "never moves"
        return None, row
    a, b = ends
    t, x, y, z, zb = t[a:b + 1], x[a:b + 1], y[a:b + 1], z[a:b + 1], zb[a:b + 1]
    row["n_kept"] = len(t)
    row["max_gap"] = float(np.diff(t).max())
    row["date"] = path.stem.split("_")[0]
    row["start_utc_s"] = int(t[0])
    row["duration_s"] = float(t[-1] - t[0])
    row["verdict"] = "kept"
    fixes = {
        "flight_id": np.full(len(t), row["flight_id"], np.int64),
        "t": (t - t[0]).astype(np.int32),
        "x": np.round(x).astype(np.int32),
        "y": np.round(y).astype(np.int32),
        "z": np.round(z).astype(np.int16),
        "zb": np.round(zb).astype(np.float32),
    }
    return fixes, row


def clean_chunk(job):
    """Clean a list of files and write the fixes of the kept ones to one parquet file; return the rows."""
    out, paths = job
    parts = []
    rows = []
    for p in paths:
        fixes, row = clean_flight(p)
        rows.append(row)
        if fixes is not None:
            parts.append(fixes)
    if parts:
        table = pa.table({c: np.concatenate([f[c] for f in parts]) for c in parts[0]})
        pq.write_table(table, out, compression="zstd")
    return rows


def study_flights(flights):
    """The rows of flights.parquet to study: kept, logged at 1 Hz, no gap longer than MAX_GAP."""
    one_hz = (flights["n_kept"] - 1) / flights["duration_s"] >= ONE_HZ
    return flights[(flights["verdict"] == "kept") & one_hz & (flights["max_gap"] <= MAX_GAP)]


def clean_files(paths, folder, workers):
    """Clean many files, write their fixes in a folder, and return one row per file."""
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(folder / f"part-{i // CHUNK:05d}.parquet", paths[i:i + CHUNK]) for i in range(0, len(paths), CHUNK)]
    rows = []
    with Pool(workers) as pool:
        for done, part in enumerate(pool.imap_unordered(clean_chunk, jobs), 1):
            rows.extend(part)
            if done % 20 == 0:
                print(f"{done}/{len(jobs)} chunks", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", choices=["france", "abroad"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N files of each set (for a test run)")
    args = ap.parse_args()
    catalog = pd.read_csv(CATALOG, usecols=["flight_id", "dept"], dtype={"dept": str})
    ids = set(catalog.loc[catalog["dept"].map(in_france), "flight_id"])
    france = []
    abroad = []
    for p in sorted(RAW.rglob("*.igc")):
        if int(p.stem.split("_")[-1]) in ids:
            france.append(p)
        else:
            abroad.append(p)
    if args.limit:
        france, abroad = france[: args.limit], abroad[: args.limit]
    if args.only != "abroad":
        rows = clean_files(france, OUT / "fixes", args.workers)
        for p in abroad:
            rows.append({"flight_id": int(p.stem.split("_")[-1]), "season": p.parent.name, "verdict": "outside France"})
        flights = pd.DataFrame(rows)
        flights.to_parquet(OUT / "flights.parquet")
        print(flights["verdict"].value_counts().to_string())
    if args.only != "france":
        flights = pd.DataFrame(clean_files(abroad, OUT / "fixes_abroad", args.workers))
        flights.to_parquet(OUT / "flights_abroad.parquet")
        print("abroad\n" + flights["verdict"].value_counts().to_string())


if __name__ == "__main__":
    main()
