"""Give a terrain class to every 25 m cell of the IGN elevation model, then to every cleaned flight.

  1. class of a cell: mean elevation of the 10 km x 10 km square centred on it, with the thresholds of
     Hernandez-Aguayo et al. 2026 (Eq. 1): plains < 300 m, hills 300-800, low mountains 800-1500,
     high mountains >= 1500. The mean uses only the cells that have an elevation; a cell has no
     class if it has no elevation itself or if less than half of its square has one;
  2. class of a fix: the class of the cell it falls in (none outside the elevation model);
  3. terrain of a flight: "flatlands" if at least 95% of its fixes are in the plains, "middle lands" if they are in the
     hills, "highlands" if they are in the mountains, low and high together; else "mixed". Fixes without a class
     count in the total.

In the IGN grids the sea and the land across the border are written as elevation 0, so 0 means missing;
values below -20 m are errors and are missing too.

Output in /Volumes/SSD_DATA/xc-motion/terrain/:
  class_25m.npy    one byte per cell (0 none, 1 plains, 2 hills, 3 low mountains, 4 high mountains); the cell
                   [i, j] is centred on x = X0 + 25 j, y = Y0 - 25 i (Lambert-93 metres)
  flights.parquet  one row per cleaned flight: flight_id, number of fixes in each class, terrain

Run: uv run python -m src.terrain.terrain --workers 8 > /Volumes/SSD_DATA/xc-motion/terrain/run.log 2>&1
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import uniform_filter

DEM = Path("/Volumes/SSD_DISANTE/IGN_France_Elevation_25m/mainland_france/geotiff")
FIXES = Path("/Volumes/SSD_DATA/xc-motion/clean/fixes")
OUT = Path("/Volumes/SSD_DATA/xc-motion/terrain")

CELL = 25
"""m, side of a cell of the IGN elevation model"""
TILE = 1000
"""cells per side of a tile"""
X0, Y0 = 75_000, 7_125_000  # m, centre of the north-west cell of the map
ROWS, COLS = 40 * TILE, 41 * TILE

HALF = 200
"""cells on each side of the centre: a square of 401 cells, 10 km"""
MIN_KNOWN = 0.5
"""share of the square that must have an elevation"""
THRESHOLDS = [300, 800, 1500]
"""m, mean elevation of the square that separates plains, hills, low and high mountains"""
CLASSES = ["none", "plains", "hills", "low mountains", "high mountains"]
TERRAINS = {"flatlands": ["plains"], "middle lands": ["hills"], "highlands": ["low mountains", "high mountains"]}
"""the terrains of the flights, each with its classes of cells"""
MIN_SHARE = 0.95
"""share of the fixes of a flight on its terrain"""


def read_row_of_tiles(i):
    """Elevations of the i-th row of tiles from the north, 0 where missing."""
    z = np.zeros((TILE, COLS), np.float32)
    top = Y0 // 1000 - 25 * i  # km, as in the file names
    for path in sorted(DEM.glob(f"D*/elevation_25m_FXX_*_{top:04d}_LAMB93_IGN69.tif")):
        left = int(path.name.split("_")[3])
        j = (left * 1000 - X0) // CELL
        with rasterio.open(path) as tile:
            z[:, j:j + TILE] = tile.read(1)
    z[z < -20] = 0
    return z


def classify(z):
    """Step 1: the class of every cell of a grid of elevations (0 where missing)."""
    size = 2 * HALF + 1
    known = uniform_filter((z != 0).astype(np.float32), size, mode="constant")  # share of the square with an elevation
    mean = uniform_filter(z, size, mode="constant") / np.maximum(known, 1e-6)
    c = np.digitize(mean, THRESHOLDS).astype(np.uint8) + 1
    c[(z == 0) | (known < MIN_KNOWN)] = 0
    return c


def make_map():
    """The class of every cell, one row of tiles at a time, with HALF more rows above and below.
    Prints how many cells have an elevation and how many fall in each class."""
    out = np.lib.format.open_memmap(OUT / "class_25m.npy", "w+", np.uint8, (ROWS, COLS))
    with_elevation = 0
    counts = np.zeros(len(CLASSES), int)
    above = np.zeros((TILE, COLS), np.float32)
    here = read_row_of_tiles(0)
    for i in range(ROWS // TILE):
        below = read_row_of_tiles(i + 1)
        c = classify(np.concatenate([above[-HALF:], here, below[:HALF]]))[HALF:-HALF]
        out[i * TILE:(i + 1) * TILE] = c
        with_elevation += np.count_nonzero(here)
        counts += np.bincount(c.ravel(), minlength=len(CLASSES))
        above, here = here, below
    out.flush()
    print("cells with an elevation", with_elevation)
    print("cells per class", dict(zip(CLASSES, counts.tolist())), flush=True)


def look_up(cells, x, y):
    """Step 2: the class of the cell each fix falls in, 0 outside the map."""
    i = (Y0 - y + CELL // 2) // CELL
    j = (x - X0 + CELL // 2) // CELL
    inside = (i >= 0) & (i < cells.shape[0]) & (j >= 0) & (j < cells.shape[1])
    c = np.zeros(len(x), np.uint8)
    c[inside] = cells[i[inside], j[inside]]
    return c


def flight_terrain(counts):
    """Step 3: the terrain of a flight from its number of fixes in each class."""
    for terrain, classes in TERRAINS.items():
        if sum(counts[CLASSES.index(c)] for c in classes) >= MIN_SHARE * sum(counts):
            return terrain
    return "mixed"


def classify_flights(path):
    """One row per flight of one file of cleaned fixes."""
    cells = np.load(OUT / "class_25m.npy", mmap_mode="r")
    fixes = pd.read_parquet(path, columns=["flight_id", "x", "y"])
    fixes["c"] = look_up(cells, fixes["x"].to_numpy(), fixes["y"].to_numpy())
    rows = []
    for flight_id, c in fixes.groupby("flight_id")["c"]:
        counts = np.bincount(c, minlength=len(CLASSES))
        rows.append({"flight_id": flight_id, **dict(zip(CLASSES, counts)), "terrain": flight_terrain(counts)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    make_map()
    rows = []
    with Pool(args.workers) as pool:
        for part in pool.imap_unordered(classify_flights, sorted(FIXES.glob("part-*.parquet"))):
            rows.extend(part)
    flights = pd.DataFrame(rows).sort_values("flight_id", ignore_index=True)
    flights.to_parquet(OUT / "flights.parquet")
    print(flights["terrain"].value_counts().to_string())


if __name__ == "__main__":
    main()
