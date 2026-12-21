"""Duration of every raw IGC file, before any cleaning: time of the last B record minus time of the first one.

Only the table of the cleaning in the report uses it, to show how the rules change the duration of the flights.
It reads only the two ends of each file. Times are UTC time of day, so a flight across midnight is taken modulo 24 h.

Output: /Volumes/SSD_DATA/xc-motion/clean/raw_duration.parquet (flight_id, raw_duration_s; missing without B records)
Run: uv run python -m src.clean.raw_duration   (about 2 min)
"""
import os
import re
from multiprocessing import Pool

import pandas as pd

from src.clean.clean import OUT, RAW

HEAD = 16_000
"""bytes read at the start of a file"""
TAIL = 8_000
"""bytes read at its end"""
B_TIME = re.compile(rb"^B(\d\d)(\d\d)(\d\d)\d{7}[NS]", re.M)


def seconds(match):
    h, m, s = match
    return 3600 * int(h) + 60 * int(m) + int(s)


def duration(text_head, text_tail):
    """Seconds from the first B record of the head to the last one of the tail, None if one is missing."""
    first = B_TIME.search(text_head)
    last = B_TIME.findall(text_tail)
    if first is None or not last:
        return None
    return (seconds(last[-1]) - seconds(first.groups())) % 86400


def raw_duration(path):
    with open(path, "rb") as f:
        head = f.read(HEAD)
        size = os.fstat(f.fileno()).st_size
        f.seek(max(0, size - TAIL))
        d = duration(head, f.read())
        if d is None:  # long header or long signature: read it all
            f.seek(0)
            text = f.read()
            d = duration(text, text)
    return int(path.stem.split("_")[-1]), d


def main():
    paths = sorted(RAW.rglob("*.igc"))
    with Pool(16) as pool:
        rows = pool.map(raw_duration, paths, chunksize=200)
    table = pd.DataFrame(rows, columns=["flight_id", "raw_duration_s"])
    table.to_parquet(OUT / "raw_duration.parquet")
    print(len(table), "files,", table["raw_duration_s"].isna().sum(), "without B records")


if __name__ == "__main__":
    main()
