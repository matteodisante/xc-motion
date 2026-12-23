"""Numbers of the section Moto e terreno and of its appendices, written to motion.tex as LaTeX commands. The parameters are the
constants of src/motion/msd.py, the rest comes from the files written by src/motion/.

Run from the repository folder: uv run python -m report.numbers.motion
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from report.numbers.clean import count
from src.motion import msd
from src.motion.msd import OUT
from src.phases.label import PHASES
from src.terrain.terrain import TERRAINS

SAME_DURATION = (2, 3)  # hours, the flights of the comparison between terrains at equal duration
SAME_SPEED = (9, 11)  # m/s, the same at equal speed
FLAT_FROM = 3000  # s, beyond it alpha(tau) is almost flat: alpha_bar is computed there too, as a check
KM_TERRAIN = "middle lands"  # the terrain of the figure on Kaplan-Meier


def short(terrain):
    return terrain.split()[0].removesuffix("lands").capitalize()  # Flat, Middle, High


def load(name):
    return json.loads((OUT / f"{name}.json").read_text())


def fitted(curve):
    """The lags of the fit, as a mask: above FIT_FROM, with an alpha."""
    return np.array([lag > msd.FIT_FROM and a is not None for lag, a in zip(curve["lags"], curve["alpha"][0])])


def alpha_bar(flights):
    """alpha_bar of some flights, from their chained MSD, without band."""
    values = flights[[str(lag) for lag in msd.LAGS]].to_numpy(float)
    keep = np.isfinite(values).sum(axis=0) >= msd.MIN_FLIGHTS
    sums = msd.day_sums(values[:, keep], np.zeros(len(values), dtype=int))
    return msd.law(msd.LAGS[keep], msd.curves(sums, np.ones(1))["chained"])["alpha_bar"]


def main():
    laws, phases = load("msd"), load("survival")
    flights = pd.read_parquet(OUT / "msd_flights.parquet")
    speed = np.sqrt(flights[str(msd.LAGS[0])]) / msd.LAGS[0]  # over the ground, rms of the steps of 10 s
    same_duration = flights[(flights["duration_s"] / 3600).between(*SAME_DURATION)]
    same_speed = flights[speed.between(*SAME_SPEED)]
    chained = {t: laws[t]["chained"] for t in TERRAINS}
    error = []  # how far the MSD is from the law in the zone of the fit
    for c in chained.values():
        error.append(np.abs(np.array(c["error"][0])[fitted(c)]).max())
    plain_top = [max(a for a in laws[t]["plain"]["alpha"][0] if a) for t in TERRAINS]
    ends_in_search = sum(phases[t]["search"]["cut"] for t in TERRAINS) / len(flights)

    numbers = {
        "Support": f"{msd.SUPPORT}",
        "PerDecade": f"{msd.PER_DECADE}",
        "Points": f"{2 * msd.SIDE + 1}",
        "Window": f"{msd.SIDE / msd.PER_DECADE}",
        "FitFrom": f"{msd.FIT_FROM}",
        "FlatFrom": f"{FLAT_FROM}",
        "MinFlights": f"{msd.MIN_FLIGHTS}",
        "Draws": f"{msd.DRAWS}",
        "BandLow": f"{msd.BAND[0]}",
        "BandHigh": f"{msd.BAND[1]}",
        "LawError": f"{100 * max(error):.0f}",
        "PlainTopLow": f"{min(plain_top):.1f}",
        "PlainTopHigh": f"{max(plain_top):.1f}",
        "SameFrom": f"{SAME_DURATION[0]}",
        "SameTo": f"{SAME_DURATION[1]}",
        "SpeedStep": f"{msd.LAGS[0]}",
        "SpeedFrom": f"{SAME_SPEED[0]}",
        "SpeedTo": f"{SAME_SPEED[1]}",
        "EndsInSearch": f"{100 * ends_in_search:.0f}",
        "KmTerrain": KM_TERRAIN,
        "KmMean": f"{phases[KM_TERRAIN]['search']['mean'][0]:.0f}",
        "KmNaive": f"{phases[KM_TERRAIN]['search']['naive_mean']:.0f}",
    }
    for terrain in TERRAINS:
        name, c, p = short(terrain), chained[terrain], phases[terrain]
        lags, alpha = np.array(c["lags"])[fitted(c)], np.array(c["alpha"][0])[fitted(c)].astype(float)  # in the zone of the fit
        found = {
            f"Alpha{name}": f"{c['alpha_bar'][0]:.2f}",
            f"LastFit{name}": f"{lags[-1]}",
            f"AlphaFirst{name}": f"{alpha[0]:.2f}",
            f"AlphaLast{name}": f"{alpha[-1]:.2f}",
            f"AlphaFlat{name}": f"{alpha[lags > FLAT_FROM].mean():.2f}",
            f"MsdFirst{name}": count(round(c["msd"][0][0])),
            f"Hour{name}": f"{c['hour'][0]:.0f}",
            f"Same{name}": f"{alpha_bar(same_duration[same_duration['terrain'] == terrain]):.2f}",
            f"Speed{name}": f"{alpha_bar(same_speed[same_speed['terrain'] == terrain]):.2f}",
            f"Success{name}": f"{p['success'][0]:.0f}",
        }
        found |= {f"{phase.capitalize()}{name}": f"{p[phase]['mean'][0]:.0f}" for phase in PHASES}
        assert not found.keys() & numbers.keys()
        numbers |= found
    for one, other in combinations(TERRAINS, 2):  # where the laws of two terrains cross
        (a, k), (b, h) = ((chained[t]["alpha_bar"][0], chained[t]["k_bar"][0]) for t in [one, other])
        numbers[f"Cross{short(one)}{short(other)}"] = f"{(h / k) ** (1 / (a - b)):.0f}"
    flat, middle, high = (np.array(chained[t]["msd"][0]) for t in TERRAINS)
    n = len(middle)  # the shortest curve
    assert (flat[:n] > middle).all() and (middle > high[:n]).all() and (flat > high).all()  # said in the appendix: the MSD never cross
    lines = ["% written by report/numbers/motion.py, do not edit"]
    lines += [rf"\newcommand{{\motion{name}}}{{{value}}}" for name, value in numbers.items()]
    Path(__file__).with_suffix(".tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
