"""Figures of the section Moto e terreno and of its appendices, in Italian and in English (_en):

  motion.pdf          MSD, alpha(tau) and K(tau) on each terrain, with the constants fitted above FIT_FROM, and there the
                      relative error (K_bar tau^alpha_bar - MSD) / MSD
  motion_phases.pdf   survival of the phases, their mean duration, success of the search
  motion_chained.pdf  alpha(tau) from the chained and from the plain MSD
  motion_km.pdf       survival of the searches on one terrain, Kaplan-Meier and naive
  motion_law.pdf      the laws K_bar tau^alpha_bar extended down to 1 s, enlarged there

Run from the repository folder: uv run python -m report.fig.motion
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from report.numbers.motion import KM_TERRAIN, fitted, load
from src.motion.msd import FIT_FROM
from src.phases.label import PHASES
from src.terrain.terrain import TERRAINS

HERE = Path(__file__).parent
COLORS = {"flatlands": "#8cc751", "middle lands": "#1f6b35", "highlands": "#b4501a"}  # as in report/fig/opening.py
MARKERS = {"flatlands": "o", "middle lands": "s", "highlands": "^"}
TEXT = {"": dict(msd="MSD (km²)", duration="durata $d$ (min)", survival="fasi più lunghe di $d$ (%)", mean="durata media (s)",
                 success="search seguite\nda climb (%)", plain="media semplice", chained="chained", naive="ingenua"),
        "_en": dict(msd="MSD (km²)", duration="duration $d$ (min)", survival="phases longer than $d$ (%)", mean="mean duration (s)",
                    success="searches followed\nby a climb (%)", plain="plain mean", chained="chained", naive="naive")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "legend.fontsize": 8, "lines.linewidth": 1.5, "lines.markersize": 3.5})


def numbers(values):
    """A list with null as an array with NaN."""
    return np.array(values, dtype=float)


def motion(laws, text):
    fig, axes = plt.subplots(2, 2, figsize=(8, 4.4), layout="constrained")
    axes = axes.ravel()
    for terrain in TERRAINS:
        c, color = laws[terrain]["chained"], COLORS[terrain]
        lags, fit = np.array(c["lags"]), fitted(c)
        a, k = c["alpha_bar"][0], c["k_bar"][0]
        for ax, name, scale, law in zip(axes, ["msd", "alpha", "k"], [1e-6, 1, 1], [k * lags ** a, a + 0 * lags, k + 0 * lags]):
            value, low, high = scale * numbers(c[name])
            ax.plot(lags, value, color=color, marker=MARKERS[terrain], label=terrain)
            ax.fill_between(lags, low, high, color=color, alpha=0.3, linewidth=0)
            ax.plot(lags[fit], scale * law[fit], color="black", linestyle="--", linewidth=1, zorder=3)
        value, low, high = 100 * numbers(c["error"])
        above = lags > FIT_FROM
        axes[3].plot(lags[above], value[above], color=color, marker=MARKERS[terrain])
        axes[3].fill_between(lags[above], low[above], high[above], color=color, alpha=0.3, linewidth=0)
        axes[1].lines[-2].set_label(rf"{terrain} ($\bar\alpha={a:.2f}$)")
        axes[2].annotate(rf"$\bar K={k:.0f}$", (lags[-1], k), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    axes[0].set_yscale("log")
    axes[0].set_ylabel(text["msd"])
    axes[1].set_ylabel(r"$\alpha(\tau)$")
    for limit in [1, 2]:  # random and straight motion
        axes[1].axhline(limit, color="#bbbbbb", linestyle="--", linewidth=1, zorder=0)
    axes[1].set_ylim(0.96, 2.04)
    white = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=1)  # over the dotted line
    axes[1].legend(loc="lower left", bbox_to_anchor=(0, 0.06), **white)
    axes[2].set_ylabel(r"$K(\tau)$ (m²/s$^{\bar\alpha}$)")
    axes[2].margins(y=0.15)
    axes[2].set_ylim(bottom=0)
    axes[3].axhline(0, color="black", linestyle="--", linewidth=1, zorder=3)
    axes[3].set_ylabel(r"$(\bar K \tau^{\bar\alpha} - \mathrm{MSD})\,/\,\mathrm{MSD}$ (%)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel(r"$\tau$ (s)")
        ax.axvline(FIT_FROM, color="#999999", linestyle=":", linewidth=1)
    axes[3].set_xlim(0.9 * FIT_FROM, 1.2e4)
    return fig


def percent_axis(ax, lowest):
    ax.set_yscale("log")
    ax.set_ylim(lowest, 110)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def draw_survival(ax, values, longest, **style):
    """A survival in percent, with its band if it has one, up to `longest` minutes."""
    value, *band = 100 * numbers(values)[..., :60 * longest + 1]
    minutes = np.arange(len(value)) / 60
    ax.plot(minutes, value, **style)
    if band:
        ax.fill_between(minutes, *band, color=style["color"], alpha=0.3, linewidth=0)
    ax.set_xlim(0, longest)


def phases(found, text):
    fig = plt.figure(figsize=(8, 4))
    grid = fig.add_gridspec(2, 6, height_ratios=[1.15, 1])
    for i, phase in enumerate(PHASES):
        ax = fig.add_subplot(grid[0, 2 * i:2 * i + 2])
        for terrain in TERRAINS:
            draw_survival(ax, found[terrain][phase]["survival"], 25, color=COLORS[terrain], label=terrain)
        percent_axis(ax, 0.1)
        ax.set_title(phase, fontsize=9)
        ax.set_xlabel(text["duration"])
        if i == 0:
            ax.set_ylabel(text["survival"])
    ax.legend(loc="upper right")
    left, right = fig.add_subplot(grid[1, :4]), fig.add_subplot(grid[1, 4:])
    for j, terrain in enumerate(TERRAINS):
        style = dict(color=COLORS[terrain], marker=MARKERS[terrain], markersize=6, linestyle="none", capsize=3)
        for ax, places, values in [(left, np.arange(3) + 0.2 * (j - 1), [found[terrain][p]["mean"] for p in PHASES]),
                                   (right, [j], [found[terrain]["success"]])]:
            value, low, high = np.transpose(values)
            ax.errorbar(places, value, [value - low, high - value], **style)
            for x, v in zip(places, value):
                ax.annotate(f"{v:.0f}", (x, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    left.set_xticks(range(3), PHASES)
    left.set_ylabel(text["mean"])
    right.set_xticks(range(3), [terrain.replace(" ", "\n") for terrain in TERRAINS], fontsize=8)
    right.set_xlim(-0.5, 2.5)
    right.set_ylabel(text["success"])
    for ax in [left, right]:
        ax.set_ylim(0, 1.2 * ax.get_ylim()[1])  # room for the values above the points
    fig.tight_layout()
    return fig


def chained(laws, text):
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.3), sharey=True)
    for ax, terrain in zip(axes, TERRAINS):
        for name, line in [("plain", "--"), ("chained", "-")]:
            c = laws[terrain][name]
            value, low, high = numbers(c["alpha"])
            color = COLORS[terrain] if name == "chained" else "#666666"
            ax.plot(c["lags"], value, line, color=color, label=text[name])
            ax.fill_between(c["lags"], low, high, color=color, alpha=0.3, linewidth=0)
        ax.axhline(2, color="#999999", linestyle=":", linewidth=1)
        ax.set_xscale("log")
        ax.set_xlim(100, 1e4)
        ax.set_title(terrain, fontsize=9)
        ax.set_xlabel(r"$\tau$ (s)")
        ax.legend(loc="upper left")
    axes[0].set_ylabel(r"$\alpha(\tau)$")
    fig.tight_layout()
    return fig


def kaplan_meier(found, text):
    r = found[KM_TERRAIN]["search"]
    fig, ax = plt.subplots(figsize=(4.6, 2.2))
    draw_survival(ax, r["survival"], 15, color=COLORS[KM_TERRAIN], label="Kaplan-Meier")
    draw_survival(ax, [r["naive"]], 15, color="#666666", linestyle="--", label=text["naive"])
    percent_axis(ax, 0.1)
    ax.set_xlabel(text["duration"])
    ax.set_ylabel(text["survival"])
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def extended_laws(laws, text):
    fig, ax = plt.subplots(figsize=(5.8, 3.6), layout="constrained")
    zoom = ax.inset_axes([0.58, 0.12, 0.38, 0.4])
    fitted_lags, below = np.array([FIT_FROM, 1e4]), np.array([1, FIT_FROM])
    for terrain in TERRAINS:
        a, k = (laws[terrain]["chained"][name][0] for name in ["alpha_bar", "k_bar"])
        ax.plot(fitted_lags, k * fitted_lags ** a, color=COLORS[terrain], label=rf"{terrain}: ${k:.0f}\,\tau^{{\,{a:.2f}}}$")
        for axis in [ax, zoom]:
            axis.plot(below, k * below ** a, "--", color=COLORS[terrain])
        zoom.annotate(f"{k:.0f}", (1, k), xytext=(6, -7), textcoords="offset points", fontsize=7)
    for axis in [ax, zoom]:
        axis.set_xscale("log")
        axis.set_yscale("log")
    zoom.set_xlim(1, 2)
    zoom.set_ylim(55, 750)
    zoom.set_xticks([1, 1.5, 2], ["1", "1.5", "2"], fontsize=7)
    zoom.set_yticks([100, 200, 500], ["100", "200", "500"], fontsize=7)
    zoom.minorticks_off()
    ax.indicate_inset_zoom(zoom, edgecolor="#666666")
    ax.axvline(FIT_FROM, color="#999999", linestyle=":", linewidth=1)
    ax.set_xlim(1, 1e4)
    ax.set_xlabel(r"$\tau$ (s)")
    ax.set_ylabel(r"$\bar K\,\tau^{\bar\alpha}$ (m²)")
    ax.legend(loc="upper left")
    return fig


def main():
    laws, found = load("msd"), load("survival")
    for lang, text in TEXT.items():
        for name, draw, data in [("motion", motion, laws), ("motion_phases", phases, found), ("motion_chained", chained, laws),
                                 ("motion_km", kaplan_meier, found), ("motion_law", extended_laws, laws)]:
            fig = draw(data, text)
            fig.savefig(HERE / f"{name}{lang}.pdf")
            plt.close(fig)


if __name__ == "__main__":
    main()
