"""How far a pilot gets in a time tau, on each terrain: the MSD, its local slope alpha, and the law MSD = K tau^alpha.

Only the open flights with a terrain are used. Four steps:

  1. MSD of one flight at the lag tau: the mean, over all the pairs of seconds tau apart, of the squared horizontal distance
     between them, summed directly; a missing second (0.5% of them) is put on the line between its neighbours. A flight enters a lag only if it lasts at least SUPPORT * tau: beyond half of the flight,
     whatever its duration, most pairs join its beginning to its end, and the slope falls. The lags are 8 per decade.
  2. MSD of a terrain, chained. At the first lag it is the mean over the flights. Then each step from a lag to the next
     multiplies it by
         mean MSD at the next lag / mean MSD at this lag,   both over the same flights: those that enter the next lag.
     The plain mean (kept only for the comparison) takes at each lag all the flights that enter it, so its flights change
     from a lag to the next. Both curves stop at the last lag that MIN_FLIGHTS flights enter.
  3. alpha(tau) = slope of the line fitted to log MSD against log tau on tau and the SIDE lags before and after it, that is
     within 0.25 decades: 5 lags, 4 next to the ends of the curve. The two ends have no neighbour on one side and get no alpha.
  4. From FIT_FROM to the last lag that has an alpha, a constant is fitted to alpha(tau): alpha_bar. Then K(tau) = MSD / tau^alpha_bar,
     and a constant is fitted to log K on the same lags. The fit of a constant is the mean. The relative error, at every lag,
     is (K_bar tau^alpha_bar - MSD) / MSD.

Bands: bootstrap over the days. The flights of one day share the weather, so whole days are drawn, with replacement, as many as
there are; everything from step 2 on is recomputed on the drawn days, DRAWS times. The band goes from the 10% to the 90%
quantile of the draws.

Output in /Volumes/SSD_DATA/xc-motion/motion/:
  msd_flights.parquet  one row per flight: flight_id, terrain, date, duration_s, and one column per lag (its value in s) with the MSD
                       of the flight in m^2, missing where the flight does not enter the lag
  msd.json             for each terrain, `chained` and `plain`: lags (s), flights (at each lag), and [value, low, high] of msd (m^2),
                       alpha, k (m^2 / s^alpha_bar) and error at each lag (alpha is null at the two ends), and of alpha_bar, k_bar and
                       hour (km, sqrt(k_bar * 3600^alpha_bar), the typical distance in one hour given by the law)

Run: ../xc-lab/common/memguard.sh 8 uv run python -m src.motion.msd   (under 1 min; --only-curves skips step 1)
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from src.clean.clean import OUT as CLEAN
from src.clean.clean import study_flights
from src.opening.opening import OUT as OPENING
from src.terrain.terrain import OUT as TERRAIN
from src.terrain.terrain import TERRAINS

OUT = Path("/Volumes/SSD_DATA/xc-motion/motion")

PER_DECADE = 8
"""lags in one decade"""
LAGS = np.unique(np.round(10 ** (np.arange(1 * PER_DECADE, 4.5 * PER_DECADE + 1) / PER_DECADE)).astype(int))
"""s, from 10 s to 9 hours, evenly spaced in log tau"""
SUPPORT = 2
"""a flight enters the lag tau if it lasts at least SUPPORT * tau: a longer lag sees mostly the two ends of the flight"""
MIN_FLIGHTS = 100
"""a curve stops at the last lag that this many flights enter"""
SIDE = 2
"""lags on each side of tau, for the slope alpha(tau): 2 / PER_DECADE = 0.25 decades"""
FIT_FROM = 500
"""s, the constants alpha_bar and K are fitted above it"""
DRAWS = 1000
"""bootstrap draws"""
BAND = (10, 90)
"""%, the quantiles of the draws that bound the bands"""


def open_flights():
    """The flights compared between terrains, open and not mixed: flight_id, date, duration_s, terrain."""
    flights = study_flights(pd.read_parquet(CLEAN / "flights.parquet"))[["flight_id", "date", "duration_s"]]
    opening = pd.read_parquet(OPENING / "flights.parquet", columns=["flight_id", "opening"])
    terrain = pd.read_parquet(TERRAIN / "flights.parquet", columns=["flight_id", "terrain"])
    flights = flights.merge(opening, on="flight_id", validate="1:1").merge(terrain, on="flight_id", validate="1:1")
    flights = flights[(flights["opening"] == "open") & (flights["terrain"] != "mixed")]
    return flights.drop(columns="opening").reset_index(drop=True)


def flight_msd(x, y, lags=LAGS):
    """MSD of one flight, given its position at every second; NaN at the lags it does not enter."""
    msd = np.full(len(lags), np.nan)
    for k, lag in enumerate(lags):
        if len(x) - 1 >= SUPPORT * lag:
            msd[k] = np.mean((x[lag:] - x[:-lag]) ** 2 + (y[lag:] - y[:-lag]) ** 2)
    return msd


def file_msd(job):
    """MSD of the flights of one file of cleaned fixes that are in the list."""
    path, ids = job
    fixes = pd.read_parquet(path, columns=["flight_id", "t", "x", "y"], filters=[("flight_id", "in", ids)])
    rows = []
    for flight_id, f in fixes.groupby("flight_id"):
        seconds = np.arange(f["t"].iloc[0], f["t"].iloc[-1] + 1)  # a missing second lies on the line between its neighbours
        x, y = (np.interp(seconds, f["t"], f[c]) for c in ["x", "y"])
        rows.append([flight_id, *flight_msd(x, y)])
    return rows


def day_sums(msd, day):
    """What the curves need, summed over the flights of each day: `first` and `last`, the MSD at the two lags of each step,
    over the flights that enter the second one, and `total` and `number`, over the flights that enter each lag."""
    enters = np.isfinite(msd)
    value = np.where(enters, msd, 0)
    parts = {"first": value[:, :-1] * enters[:, 1:], "last": value[:, 1:], "total": value, "number": enters.astype(float)}
    sums = {}
    for name, part in parts.items():
        sums[name] = np.zeros((day.max() + 1, part.shape[1]))
        np.add.at(sums[name], day, part)
    return sums


def curves(sums, times):
    """Chained and plain MSD when day d is taken times[d] times."""
    first, last, total, number = (times @ sums[name] for name in ["first", "last", "total", "number"])
    plain = total / number
    return {"chained": plain[0] * np.cumprod(np.r_[1, last / first]), "plain": plain}


def local_slope(lags, msd):
    """alpha(tau): slope of log MSD against log tau on tau and its SIDE neighbours on each side; NaN at the two ends."""
    alpha = np.full(len(lags), np.nan)
    for k in range(1, len(lags) - 1):
        near = slice(max(k - SIDE, 0), k + SIDE + 1)
        alpha[k] = np.polyfit(np.log(lags[near]), np.log(msd[near]), 1)[0]
    return alpha


def law(lags, msd):
    """alpha(tau), K(tau), and the constants fitted to them on the lags above FIT_FROM that have an alpha."""
    alpha = local_slope(lags, msd)
    fit = (lags > FIT_FROM) & np.isfinite(alpha)
    alpha_bar = alpha[fit].mean()
    k = msd / lags ** alpha_bar
    k_bar = np.exp(np.log(k[fit]).mean())
    return {"msd": msd, "alpha": alpha, "k": k, "alpha_bar": alpha_bar, "k_bar": k_bar,
            "error": k_bar * lags ** alpha_bar / msd - 1,
            "hour": np.sqrt(k_bar * 3600 ** alpha_bar) / 1000}


def day_draws(days, seed=0):
    """How many times each day is taken in each draw, (DRAWS, days)."""
    return np.random.default_rng(seed).multinomial(days, np.full(days, 1 / days), size=DRAWS)


def with_band(value, draws):
    """[value, low, high], each a number or a list, with null where there is no value."""
    low, high = np.percentile(draws, BAND, axis=0)
    return [np.where(np.isfinite(a), a, None).tolist() for a in (value, low, high)]


def terrain_law(msd, date):
    """The two curves of one terrain, their laws and their bands."""
    flights = np.isfinite(msd).sum(axis=0)
    keep = flights >= MIN_FLIGHTS
    lags, msd = LAGS[keep], msd[:, keep]
    day = np.unique(date, return_inverse=True)[1]
    sums = day_sums(msd, day)
    found = curves(sums, np.ones(day.max() + 1))
    drawn = [curves(sums, times) for times in day_draws(day.max() + 1)]
    out = {}
    for name in found:
        value, draws = law(lags, found[name]), [law(lags, d[name]) for d in drawn]
        out[name] = {"lags": lags.tolist(), "flights": flights[keep].tolist(), "days": int(day.max() + 1),
                     **{q: with_band(value[q], np.array([d[q] for d in draws])) for q in value}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only-curves", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.only_curves:
        flights = open_flights()
        jobs = [(path, flights["flight_id"].tolist()) for path in sorted((CLEAN / "fixes").glob("part-*.parquet"))]
        rows = []
        with Pool(args.workers) as pool:
            for part in pool.imap_unordered(file_msd, jobs):
                rows.extend(part)
        table = pd.DataFrame(rows, columns=["flight_id", *map(str, LAGS)])
        table = flights.merge(table, on="flight_id", validate="1:1")
        assert len(table) == len(flights)
        table.to_parquet(OUT / "msd_flights.parquet")
    table = pd.read_parquet(OUT / "msd_flights.parquet")
    result = {}
    for terrain in TERRAINS:
        here = table[table["terrain"] == terrain]
        result[terrain] = terrain_law(here[[str(lag) for lag in LAGS]].to_numpy(float), here["date"].to_numpy())
        for name, c in result[terrain].items():
            print(f"{terrain}, {name}: tau {c['lags'][0]}-{c['lags'][-1]} s, alpha_bar {np.round(c['alpha_bar'], 3)}, "
                  f"K {np.round(c['k_bar'], 2)}, km in one hour {np.round(c['hour'], 1)}")
    (OUT / "msd.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
