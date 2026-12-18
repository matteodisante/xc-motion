"""Tables for the report appendix: rows of flights.parquet for four example flights (one per verdict or
logging rate) and the first fixes of the 1 Hz example.

Run from the repository folder: uv run python -m report.tables.examples
"""
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.clean.clean import ONE_HZ

CLEAN = Path("/Volumes/SSD_DATA/xc-motion/clean")
HERE = Path(__file__).parent


def pick_flights(flights):
    """A 1 Hz flight (at least 90% of the seconds logged) with pressure altitude, from part 100; a 5 s flight;
    a flight outside France; one that never moves."""
    fixes = pq.read_table(CLEAN / "fixes" / "part-00100.parquet").to_pandas()
    ids = fixes["flight_id"].unique()
    share = (flights["n_kept"] - 1) / flights["duration_s"]
    one_hz = flights[flights["flight_id"].isin(ids) & (share >= ONE_HZ) & ~flights["baro_zero"].astype(bool)]
    first = one_hz.sort_values("flight_id").iloc[0]
    five = flights[(flights["verdict"] == "kept") & (flights["median_dt"] == 5)].sort_values("flight_id").iloc[0]
    outside = flights[flights["verdict"] == "outside France"].sort_values("flight_id").iloc[0]
    never = flights[flights["verdict"] == "never moves"].sort_values("flight_id").iloc[0]
    return [first, five, outside, never], fixes[fixes["flight_id"] == first["flight_id"]]


def cell(v):
    if pd.isna(v):
        return "--"
    if isinstance(v, float) and v == int(v):
        return f"{int(v)}"
    if isinstance(v, float):
        return f"{v:.0f}"
    return str(v).replace("_", r"\_")


def main():
    flights = pd.read_parquet(CLEAN / "flights.parquet")
    chosen, fixes = pick_flights(flights)
    cols = ["flight_id", "season", "date", "n_b", "n_valid", "n_ordered", "n_no_jumps", "n_kept", "median_dt",
            "max_gap", "start_utc_s", "duration_s", "baro_zero", "verdict"]
    lines = [r"\begin{tabular}{l" + "r" * len(chosen) + "}", r"\toprule"]
    for c in cols:
        lines.append(r"\texttt{" + c.replace("_", r"\_") + "} & " + " & ".join(cell(r.get(c)) for r in chosen) + r" \\")
        if c == "flight_id":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "flights_example.tex").write_text("\n".join(lines) + "\n")

    head = fixes.head(6)
    lines = [r"\begin{tabular}{rrrrrr}", r"\toprule",
             r"\texttt{flight\_id} & \texttt{t} & \texttt{x} & \texttt{y} & \texttt{z} & \texttt{zb} \\", r"\midrule"]
    for r in head.itertuples():
        lines.append(f"{r.flight_id} & {r.t} & {r.x} & {r.y} & {r.z} & {cell(r.zb)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "fixes_example.tex").write_text("\n".join(lines) + "\n")
    print([r["flight_id"] for r in chosen])


if __name__ == "__main__":
    main()
