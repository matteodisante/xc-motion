"""Figure: mainland France in Lambert-93 coordinates, with the origin point (phi0, lambda0), the two standard
parallels and the point (0, 0).

Outline: france_outline.geojson, the simplified outline of metropolitan France from
https://github.com/gregoiredavid/france-geojson (metropole-version-simplifiee.geojson, from IGN data,
Licence Ouverte); Corsica is left out, as in the analysis.

Run from the repository folder: uv run python report/fig/lambert.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pyproj import Transformer

HERE = Path(__file__).parent
TEXT = {"": ["Francia", "la carta intera", "zoom sulla Francia"],  # Italian report
        "_en": ["France", "the whole map", "zoom on France"]}  # English translation
TO_L93 = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)
TO_LONLAT = Transformer.from_crs("EPSG:2154", "EPSG:4326", always_xy=True)


def mainland_rings():
    """The outer rings of the mainland polygons, in Lambert-93 km."""
    shape = json.loads((HERE / "france_outline.geojson").read_text())["geometry"]
    rings = []
    for polygon in shape["coordinates"]:
        lon, lat = np.array(polygon[0]).T
        if lon.mean() > 8.4 and lat.mean() < 43.2:  # Corsica
            continue
        x, y = TO_L93.transform(lon, lat)
        rings.append((x / 1000, y / 1000))
    return rings


def parallel(lat):
    lon = np.linspace(-6, 11, 200)
    x, y = TO_L93.transform(lon, np.full_like(lon, lat))
    return x / 1000, y / 1000


def main(lang):
    france, whole, zoom = TEXT[lang]
    rings = mainland_rings()
    lon0, lat0 = TO_LONLAT.transform(0, 0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 4), gridspec_kw={"width_ratios": [1, 2.2]})

    for ax in (a, b):
        for x, y in rings:
            ax.fill(x, y, color="0.85", edgecolor="0.3", linewidth=0.6)
        ax.plot(700, 6600, "o", color="C3", markersize=5)
        ax.set_aspect("equal")
        ax.set_xlabel("x (km)")
    a.set_ylabel("y (km)")

    a.plot(0, 0, "s", color="k", markersize=5)
    a.annotate("(0, 0)", (0, 0), (60, 250), fontsize=9)
    a.annotate(france, (700, 6600), (120, 5600), fontsize=9)
    a.set_xlim(-300, 1500)
    a.set_ylim(-300, 7400)
    a.set_title(whole, fontsize=10)

    for lat, name in [(44, r"$\varphi_2 = 44^\circ$N"), (49, r"$\varphi_1 = 49^\circ$N")]:
        x, y = parallel(lat)
        b.plot(x, y, "--", color="C0", linewidth=1)
        b.annotate(name, (x[-1], y[-1]), (1140, y[-1] + 20 if lat == 49 else y[-1] + 20), fontsize=9, color="C0")
    b.annotate(r"$\varphi_0 = 46.5^\circ$N, $\lambda_0 = 3^\circ$E" + "\n" + r"$(x, y) = (700, 6600)$ km",
               (700, 6600), (740, 6620), fontsize=9, color="C3")
    b.set_xlim(50, 1420)
    b.set_ylim(6020, 7150)
    b.set_title(zoom, fontsize=10)

    fig.tight_layout()
    fig.savefig(HERE / f"lambert{lang}.pdf")
    print(f"(0, 0) is at lon {lon0:.2f}, lat {lat0:.2f}")


if __name__ == "__main__":
    for lang in TEXT:
        main(lang)
