# xc-motion

How paraglider motion changes with terrain, and alone vs in a group. Flights of the FFVL, mainland France.

**[Documentation of the code](https://matteodisante.github.io/xc-motion/)**

## Structure

```
src/            the code, one folder per step
tests/          its tests, same folders
docs/           the template of the HTML documentation
report/         the report, with the scripts that write its numbers, tables and figures
methods_pdfs/   one PDF per method that needs explaining
plan.md         the steps and their status
logbook/        what was done, found and decided, newest day first
```

Data are not in the repo. Each step writes to its own folder in `/Volumes/SSD_DATA/xc-motion/`.

## Steps

Run them in this order. Each one reads what the previous ones wrote.

| step | what it does | run |
|---|---|---|
| clean | raw IGC files → clean fixes, in metres and seconds | `src.clean.clean` |
| | duration of each raw file, for a table of the report | `src.clean.raw_duration` |
| terrain | the terrain of each flight: flatlands, middle lands, highlands or mixed | `src.terrain.terrain` |
| opening | open flights, that land far from the takeoff, and closed ones, that come back | `src.opening.opening` |
| phases | 0. what the flights say about the thresholds | `src.phases.thresholds` |
| | 1. three yes/no questions, every second | `src.phases.variables` |
| | 2. a rule and a vote cut each flight into transition, search, climb | `src.phases.label` |
| | check: phases with other votes, and against Vilpellet | `src.phases.compare` |
| | check: a hidden Markov model gives the same phases | `src.phases.hmm.check` |
| motion | MSD, its exponent alpha and the law K tau^alpha, on each terrain | `src.motion.msd` |
| | how long each phase lasts, and how often a search finds a climb | `src.motion.survival` |

To run one, for example `src.phases.label`, with at most 8 GB of memory:

```
../xc-lab/common/memguard.sh 8 uv run python -m src.phases.label
```

## Help

The documentation is written in the code. The top of each file says what it does, what it reads, what it writes
(column by column) and how to run it. The HTML pages are built from there, again at every push. To see them before:

```
uv run pdoc src -t docs
```

The thresholds are the constants in capitals at the top of each file. Change them there and nowhere else.

## Example: the climbs of one flight

```python
import pandas as pd

DATA = "/Volumes/SSD_DATA/xc-motion"
phases = pd.read_parquet(f"{DATA}/phases/phases.parquet")
flight = phases["flight_id"].iloc[0]  # the first one, or any other
phases = phases[phases["flight_id"] == flight]
fixes = pd.read_parquet(f"{DATA}/clean/fixes", filters=[("flight_id", "==", flight)])

for climb in phases[phases["phase"] == "climb"].itertuples():
    f = fixes[fixes["t"].between(climb.t_start, climb.t_end)]
    print(climb.t_start, climb.t_end, f["z"].iloc[-1] - f["z"].iloc[0], "m")
```

## Tests and report

```
uv run pytest
report/build.sh
```
