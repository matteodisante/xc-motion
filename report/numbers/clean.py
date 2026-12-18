"""Numbers of the sections Dati and Pulizia and of the Lambert-93 appendix, written to clean.tex as LaTeX
commands. The thresholds are the constants of src/clean/clean.py, the rest is computed from the cleaned data.

Run from the repository folder: uv run python -m report.numbers.clean   (a few seconds)
"""
from pathlib import Path

import pandas as pd
from pyproj import Proj

from src.clean.clean import GROUND_SPEED, GROUND_WINDOW, MAX_GAP, MAX_SPEED, ONE_HZ, OUT, study_flights

JUMP_LOSS = 0.05  # a flight loses many fixes to the jumps if it loses more than this share
LATITUDES = [42.5, 44, 46.5, 49, 51]  # deg, columns of the table of the Lambert-93 scale


def count(n):
    return f"{n:,}".replace(",", r"\,")


def percent(mask):
    return f"{100 * mask.mean():.1f}"


def hours(seconds):
    """Two cells of the table of the cleaning: median duration, and its 10% and 90% quantiles, in hours."""
    low, median, high = (seconds.dropna() / 3600).quantile([0.1, 0.5, 0.9])
    return f"{median:.2f} & {low:.2f}--{high:.2f}"


def main():
    flights = pd.read_parquet(OUT / "flights.parquet")
    flights = flights.merge(pd.read_parquet(OUT / "raw_duration.parquet"), on="flight_id", how="left")
    kept = flights[flights["verdict"] == "kept"]
    hz = kept[(kept["n_kept"] - 1) / kept["duration_s"] >= ONE_HZ]
    study = study_flights(flights)
    abroad = pd.read_parquet(OUT / "flights_abroad.parquet")
    abroad = abroad[abroad["verdict"] == "kept"]
    ground = 1 - study["n_kept"] / study["n_no_jumps"]
    scale = [1000 * (Proj("EPSG:2154").get_factors(3, lat).parallel_scale - 1) for lat in LATITUDES]

    numbers = {
        # thresholds
        "MaxSpeed": f"{MAX_SPEED:.0f}",
        "MaxSpeedKmh": f"{3.6 * MAX_SPEED:.0f}",
        "GroundWindow": f"{GROUND_WINDOW}",
        "GroundSpeed": f"{GROUND_SPEED:.0f}",
        "OneHzShare": f"{100 * ONE_HZ:.0f}",
        "MaxGap": f"{MAX_GAP}",
        # flights
        "Raw": count(len(flights)),
        "France": count((flights["verdict"] != "outside France").sum()),
        "Kept": count(len(kept)),
        "OneHz": count(len(hz)),
        "OneHzOfKept": f"{100 * len(hz) / len(kept):.1f}",
        "Dropped": count((flights["verdict"] != "outside France").sum() - len(kept)),  # no track left
        "Gap": count(len(hz) - len(study)),  # at 1 Hz but with a gap longer than MAX_GAP
        "GapPct": f"{100 * (1 - len(study) / len(hz)):.1f}",
        "Study": count(len(study)),
        "StudyHours": f"{study['duration_s'].median() / 3600:.1f}",
        "StudyFixes": f"{study['n_kept'].sum() / 1e9:.2f}",  # billions
        "Abroad": count(len(abroad)),
        "Neighbours": count(len(kept) + len(abroad)),  # possible neighbours, alone test
        # durations, one per row of the table: of the raw track in the first two, of the cleaned one in the others
        "RawDuration": hours(flights["raw_duration_s"]),
        "FranceDuration": hours(flights.loc[flights["verdict"] != "outside France", "raw_duration_s"]),
        "KeptDuration": hours(kept["duration_s"]),
        "StudyDuration": hours(study["duration_s"]),
        "NeighboursDuration": hours(pd.concat([kept["duration_s"], abroad["duration_s"]])),
        # what each step removes, % of the flights to study
        "InvalidPct": percent(study["n_valid"] < study["n_b"]),
        "TimePct": percent(study["n_ordered"] < study["n_valid"]),
        "JumpPct": percent(study["n_no_jumps"] < study["n_ordered"]),
        "JumpLoss": f"{100 * JUMP_LOSS:.0f}",
        "JumpLossFlights": count((1 - study["n_no_jumps"] / study["n_ordered"] > JUMP_LOSS).sum()),
        "GroundPct": percent(ground > 0),
        "GroundMedian": f"{100 * ground[ground > 0].median():.2f}",  # % of the track, flights touched
        "NoBaroPct": percent(study["baro_zero"].astype(bool)),
        # Lambert-93: k - 1 in m per km at LATITUDES
        "LambertLatitudes": " & ".join(rf"${lat:g}^\circ$" for lat in LATITUDES),
        "LambertScale": " & ".join(f"${k:+.1f}$" if abs(k) > 0.05 else "$0$" for k in scale),
    }
    lines = ["% written by report/numbers/clean.py, do not edit"]
    lines += [rf"\newcommand{{\clean{name}}}{{{value}}}" for name, value in numbers.items()]
    Path(__file__).with_suffix(".tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
