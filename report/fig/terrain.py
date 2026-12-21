"""Figure: the terrain class of every point of mainland France, one point per km; grey where there is no class.

Run from the repository folder: uv run python report/fig/terrain.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

HERE = Path(__file__).parent
MAP = "/Volumes/SSD_DATA/xc-motion/terrain/class_25m.npy"
COLORS = ["#b8b8b8", "#dbe7b5", "#a3b86c", "#c08a4a", "#6b3a1e"]
NAMES = {"": ["senza classe", "pianura", "collina", "bassa montagna", "alta montagna"],  # Italian report
         "_en": ["no class", "plains", "hills", "low mountains", "high mountains"]}  # English translation

cells = np.array(np.load(MAP, mmap_mode="r")[::40, ::40])
for lang, names in NAMES.items():
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(cells, cmap=ListedColormap(COLORS), vmin=0, vmax=4, extent=[75, 1100, 6125, 7125], interpolation="nearest")
    ax.set_xlabel("$x$ (km)")
    ax.set_ylabel("$y$ (km)")
    ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, names)], loc="upper left", fontsize=7, framealpha=1)
    fig.tight_layout()
    fig.savefig(HERE / f"terrain{lang}.pdf", dpi=200)
