"""Numbers of the section Voli open e closed, written to opening.tex as LaTeX commands. The thresholds are the constants of
src/opening/opening.py, the rest comes from its output, from the terrains and from the FFVL catalogue.

Run from the repository folder: uv run python -m report.numbers.opening
"""
from pathlib import Path

import pandas as pd

from report.numbers.clean import count, percent
from src.clean.clean import OUT as CLEAN
from src.clean.clean import study_flights
from src.opening.opening import CLOSED, OPEN, OUT
from src.terrain.terrain import OUT as TERRAIN
from src.terrain.terrain import TERRAINS

CATALOGUE = "/Volumes/SSD_DISANTE/paragliders/ffvl_cfd_igc/catalog/catalog.csv"
BIN = 0.05  # width of a bin of the figure; CLOSED and OPEN fall on the edge of a bin


def study_openings():
    """One row per flight to study: flight_id, duration_s, rho, opening, terrain."""
    flights = study_flights(pd.read_parquet(CLEAN / "flights.parquet"))[["flight_id", "duration_s"]]
    flights = flights.merge(pd.read_parquet(OUT / "flights.parquet"), on="flight_id", validate="1:1")
    return flights.merge(pd.read_parquet(TERRAIN / "flights.parquet", columns=["flight_id", "terrain"]), on="flight_id", validate="1:1")


def main():
    flights = study_openings()
    kinds = pd.read_csv(CATALOGUE, usecols=["flight_id", "flight_type"]).drop_duplicates("flight_id")
    kinds["flight_id"] = kinds["flight_id"].astype(str)
    flights["kind"] = flights["flight_id"].astype(str).map(kinds.set_index("flight_id")["flight_type"])
    assert flights["kind"].notna().all()
    free = flights[flights["kind"].str.startswith("Dist")]  # free distance: "Dist libre", "Dist 1 pt", "Dist 2 pts", "Dist 3 pts"
    used = flights[(flights["opening"] == "open") & (flights["terrain"] != "mixed")]

    numbers = {
        "Open": f"{OPEN}",
        "Closed": f"{CLOSED}",
        "Bin": f"{BIN}",
        "Used": count(len(used)),
        "Free": count(len(free)),
        "FreeOpen": percent(free["opening"] == "open"),
        "FreeClosed": percent(free["opening"] == "closed"),
    }
    for terrain in TERRAINS:
        here = flights[flights["terrain"] == terrain]
        name = terrain.split()[0].removesuffix("lands").capitalize()  # Flat, Middle, High
        numbers[f"{name}Open"] = percent(here["opening"] == "open")
        numbers[f"{name}Closed"] = percent(here["opening"] == "closed")
    lines = ["% written by report/numbers/opening.py, do not edit"]
    lines += [rf"\newcommand{{\opening{name}}}{{{value}}}" for name, value in numbers.items()]
    Path(__file__).with_suffix(".tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
