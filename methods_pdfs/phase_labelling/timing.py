"""How long the three steps of src/phases take, measured on copies of one real flight and scaled to all the study
flights. Writes timing.tex; run it once, by hand (about one minute):

    ../xc-lab/common/memguard.sh 8 uv run python -m methods_pdfs.phase_labelling.timing
"""
import re
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from methods_pdfs.phase_labelling.make import HERE, example_flight
from src.phases import label, train, variables

FILES = 8
FLIGHTS = 250  # copies of the flight in each file
ROUNDS = 20  # rounds of training assumed in the estimate
STUDY_FIXES = float(re.search(r"cleanStudyFixes}{([\d.]+)}", (HERE / "../../report/numbers/clean.tex").read_text())[1]) * 1e9


def use_folder(folder):
    variables.OUT = folder


def clock(pool, function, jobs):
    begin = time.time()
    pool.map(function, jobs, chunksize=1)
    return time.time() - begin


def main():
    flight, _ = example_flight()
    flights = pd.concat([flight.assign(flight_id=i) for i in range(FLIGHTS)])
    model = train.first_model()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "symbols").mkdir()
        fixes = [folder / f"part-{i:05d}.parquet" for i in range(FILES)]
        for path in fixes:
            flights.to_parquet(path, index=False)
        symbols = [folder / "symbols" / path.name for path in fixes]
        with Pool(8, initializer=use_folder, initargs=(folder,)) as pool:
            took_variables = clock(pool, variables.symbols_of_part, [(path, set(range(FLIGHTS))) for path in fixes])
            clock(pool, train.counts_of_part, [(path, model) for path in symbols])  # compiles the loops
            took_round = clock(pool, train.counts_of_part, [(path, model) for path in symbols])
            took_label = clock(pool, label.phases_of_part, [(path, model) for path in symbols])
    minutes = STUDY_FIXES / (FILES * len(flights)) / 60
    numbers = {"Rounds": ROUNDS, "Variables": took_variables * minutes, "Round": took_round * minutes * 60,
               "Train": took_round * minutes * ROUNDS, "Label": took_label * minutes}
    lines = ["% written by timing.py, do not edit"]
    for name, value in numbers.items():
        lines.append(rf"\newcommand{{\time{name}}}{{{np.ceil(value):.0f}}}")
    (HERE / "timing.tex").write_text("\n".join(lines) + "\n")
    print(numbers)


if __name__ == "__main__":
    main()
