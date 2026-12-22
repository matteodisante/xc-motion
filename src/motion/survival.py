"""How long each phase lasts on each terrain, and how often a search finds a climb.

Only the open flights with a terrain, the same as in src/motion/msd.py.

  Survival S(d): the probability that a phase lasts longer than d seconds. The last phase of a flight is cut by the landing: it
  is only known to last at least what was seen. The Kaplan-Meier estimator uses it for what it says: with n(d) the phases seen
  for at least d seconds, and e(d) those that end at exactly d seconds (by a change of phase, not by the landing),
      S(d) = product over d' <= d of (1 - e(d') / n(d')).
  A cut phase counts in n(d) as long as it is seen, and never in e(d). The naive estimate (kept only for the comparison) leaves
  the cut phases out. The first phase of a flight is left out of both: its beginning is not seen.
  Mean duration: the area under S(d).
  Search success: of the searches followed by another phase, the percent followed by a climb. Here the first phase of a flight counts
  too: how it ends is seen.

Bands: bootstrap over the days, as in src/motion/msd.py.

Output in /Volumes/SSD_DATA/xc-motion/motion/:
  survival.json  for each terrain: `days`; for each phase `phases` (how many), `cut` (how many of them are cut by the landing),
                 `d` (s) and [value, low, high] of `survival` at d and of `mean` (s), `naive` and `naive_mean` (values only), and
                 `left` (survival after the longest phase seen, 0 if the curve reaches the end);
                 `searches` (how many are followed by another phase) and `success` (%, [value, low, high])

Run: ../xc-lab/common/memguard.sh 6 uv run python -m src.motion.survival   (under 1 min)
"""
import json

import numpy as np
import pandas as pd

from src.motion.msd import OUT, day_draws, open_flights, with_band
from src.phases.label import PHASES
from src.phases.variables import OUT as PHASES_OUT
from src.terrain.terrain import TERRAINS


def phase_table(runs):
    """One row per phase, sorted by flight and time, with: duration (s, both ends included), `first` and `cut`
    (the first and the last phase of its flight) and `next` (the phase after it)."""
    runs = runs.sort_values(["flight_id", "t_start"], ignore_index=True)
    flight = runs["flight_id"]
    runs = runs.assign(duration=runs["t_end"] - runs["t_start"] + 1, first=flight != flight.shift(), cut=flight != flight.shift(-1))
    return runs.assign(next=runs["phase"].shift(-1).where(~runs["cut"]))


def survival(ended, seen):
    """Kaplan-Meier survival after 0, 1, 2, ... seconds. ended[d] = phases that end at d seconds, seen[d] = all the phases, cut or
    not, whose duration is d."""
    at_risk = np.cumsum(seen[::-1])[::-1]  # phases seen for at least d seconds
    return np.cumprod(1 - ended / np.maximum(at_risk, 1))


def mean_duration(s):
    """Area under the survival, which is constant between a second and the next."""
    return s.sum()


def by_day(day, days, duration, longest):
    """How many phases of each day last d seconds, (days, longest + 1)."""
    return np.bincount(day * (longest + 1) + duration, minlength=days * (longest + 1)).reshape(days, longest + 1).astype(np.float32)


def terrain_phases(table, draws):
    """Survival, mean duration and search success of one terrain; `draws` says how many times each day is taken."""
    days = draws.shape[1]
    out = {"days": days}
    for phase in PHASES:
        p = table[(table["phase"] == phase) & ~table["first"]]
        day, duration, cut = (p[c].to_numpy() for c in ["day", "duration", "cut"])
        longest = duration.max()
        ended, seen = by_day(day[~cut], days, duration[~cut], longest), by_day(day, days, duration, longest)
        s = survival(ended.sum(axis=0), seen.sum(axis=0))
        naive = survival(ended.sum(axis=0), ended.sum(axis=0))
        drawn = np.array([survival(e, n) for e, n in zip(draws @ ended, draws @ seen)])
        out[phase] = {"phases": len(p), "cut": int(cut.sum()), "d": list(range(longest + 1)), "left": float(s[-1]),
                      "survival": with_band(s, drawn), "mean": with_band(mean_duration(s), drawn.sum(axis=1)),
                      "naive": naive.tolist(), "naive_mean": float(mean_duration(naive))}
    searches = table[(table["phase"] == "search") & ~table["cut"]]
    found = np.bincount(searches["day"], searches["next"] == "climb", minlength=days)
    every = np.bincount(searches["day"], minlength=days)
    out["searches"] = len(searches)
    out["success"] = with_band(100 * found.sum() / every.sum(), 100 * (draws @ found) / (draws @ every))
    return out


def main():
    runs = pd.read_parquet(PHASES_OUT / "phases.parquet")
    table = phase_table(runs.merge(open_flights()[["flight_id", "date", "terrain"]], on="flight_id", validate="m:1"))
    result = {}
    for terrain in TERRAINS:
        here = table[table["terrain"] == terrain]
        day = np.unique(here["date"], return_inverse=True)[1]
        result[terrain] = terrain_phases(here.assign(day=day), day_draws(day.max() + 1).astype(np.float32))
        for phase in PHASES:
            r = result[terrain][phase]
            print(f"{terrain}, {phase}: {r['phases']} phases, {r['cut']} cut, mean {np.round(r['mean'], 1)} s, "
                  f"naive {r['naive_mean']:.1f} s, S at the end {r['left']:.4f}")
        print(f"{terrain}, search success: {np.round(result[terrain]['success'], 1)} %")
    (OUT / "survival.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
