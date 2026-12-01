"""One look for every figure of the rule comparison (section 4).

Colour = the rule variant, the same in every figure of the notebook:

    frozen (no plasticity)          near-black
    van Rossum, STDP only           dark blue
    van Rossum, STDP + ADS          aqua (teal)
    Gütig                           amber
    calcium (Graupner & Brunel)     red

Line style = the network: PING solid, COBA dotted.

Figures have three columns, one per rule (van Rossum | Gütig | calcium); the van
Rossum column carries both of its variants. Parameter sweeps use shades of the
variant's colour, light (small value) to dark (large value).

The four hues were checked with the dataviz palette validator (all pairs, light
background): worst colour-blind separation dE 10.2, worst normal-vision dE 17.2.
Amber and aqua are below 3:1 contrast on white, so every figure has a legend and
lines are at least 1.6 pt wide.

Only numpy and matplotlib are needed (the notebook does not import snnlab).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex, to_rgb
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent  # plasticity rules/4_rule_comparison
FOLDER = HERE.parent  # plasticity rules
REPO = FOLDER.parent  # repository root (experiments/theme.py)
DATA = FOLDER / "data" / "4_rule_comparison"  # generated, ignored by Git
RESULTS = HERE / "results"  # figures, kept by Git

# ---------------------------------------------------------------------------
# Identity of every curve
# ---------------------------------------------------------------------------

FROZEN = "frozen"
VARIANTS = ("vr", "vr_ads", "gutig", "calcium")  # the four plastic variants
COLORS = {
    FROZEN: "#191919",
    "vr": "#1757ac",  # dark blue
    "vr_ads": "#00b894",  # aqua
    "gutig": "#f2a600",  # amber
    "calcium": "#ec4647",  # red
}
LABELS = {
    FROZEN: "frozen",
    "vr": "van Rossum: STDP",
    "vr_ads": "van Rossum: STDP + ADS",
    "gutig": "Gütig",
    "calcium": "calcium (Graupner–Brunel)",
}
SHORT = {
    FROZEN: "frozen",
    "vr": "vR STDP",
    "vr_ads": "vR STDP+ADS",
    "gutig": "Gütig",
    "calcium": "calcium",
}
# Light and dark ends of each variant's ramp (parameter sweeps). The light end
# keeps at least 2:1 contrast on white.
RAMPS = {
    "vr": ("#6aabf1", "#0e3d7e"),
    "vr_ads": ("#3fcaa8", "#005c48"),
    "gutig": ("#f2a600", "#6b4300"),
    "calcium": ("#f2797a", "#7f1415"),
    FROZEN: ("#9c9c9c", "#191919"),
}

# The three columns: one per rule, with the variants each one carries.
COLUMNS = ("vanrossum", "gutig", "calcium")
COLUMN_TITLES = {
    "vanrossum": "van Rossum et al. 2000",
    "gutig": "Gütig et al. 2003",
    "calcium": "Graupner & Brunel 2012",
}
COLUMN_VARIANTS = {
    "vanrossum": ("vr", "vr_ads"),
    "gutig": ("gutig",),
    "calcium": ("calcium",),
}

# Networks: line style.
NETWORKS = ("ping", "coba")
NET_LABELS = {"ping": "PING", "coba": "COBA"}
NET_LS = {"ping": "-", "coba": ":"}
NET_LW = {"ping": 1.6, "coba": 2.0}  # dotted lines need a little more ink

# Conditions of section 3 (common/trained_networks.CONDITIONS) behind each variant.
SECTION3_CONDITION = {
    FROZEN: "frozen",
    "vr": "vr",
    "vr_ads": "vr_cell",
    "gutig": "gutig",
    "calcium": "calcium",
}


def line_kw(variant, network=None, **extra):
    """Colour, style and width of one curve; ``network`` sets the line style."""
    kw = dict(color=COLORS[variant], lw=1.6, ls="-")
    if network is not None:
        kw.update(ls=NET_LS[network], lw=NET_LW[network])
    kw.update(extra)
    return kw


def ramp(variant, n):
    """``n`` shades of a variant's colour, light to dark (hex strings)."""
    if n == 1:
        return [COLORS[variant]]
    light, dark = (np.array(to_rgb(c)) for c in RAMPS[variant])
    return [to_hex(light + (dark - light) * k / (n - 1)) for k in range(n)]


def tint(color, amount):
    """Mix a colour with white (amount 0 = unchanged, 1 = white)."""
    rgb = np.array(to_rgb(color))
    return to_hex(rgb + (1.0 - rgb) * amount)


# ---------------------------------------------------------------------------
# Theme and figure helpers
# ---------------------------------------------------------------------------


def apply_theme():
    """The repository theme (experiments/theme.py) if it imports, then our sizes.

    The theme only sets fonts and axes; every colour here is set explicitly.
    """
    try:
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        from experiments import theme as repo_theme  # type: ignore

        repo_theme.apply()
    except Exception:  # noqa: BLE001 - the notebook must run without the repo theme
        pass
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
        }
    )


def three_columns(nrows, *, height=2.6, width=15.0, sharex="col", sharey=False, titles=True):
    """A figure with one column per rule. Returns (fig, axes[nrows, 3])."""
    fig, axes = plt.subplots(
        nrows,
        3,
        figsize=(width, height * nrows + 0.6),
        sharex=sharex,
        sharey=sharey,
        squeeze=False,
        constrained_layout=True,
    )
    if titles:
        for col, rule in enumerate(COLUMNS):
            axes[0, col].set_title(COLUMN_TITLES[rule], fontweight="bold")
    return fig, axes


def network_legend(ax, networks=NETWORKS, **kw):
    """A small legend that reads line style as the network.

    Added as an extra artist, so it does not replace the axis' own legend.
    """
    handles = [
        Line2D([], [], color="#555555", ls=NET_LS[n], lw=NET_LW[n], label=NET_LABELS[n])
        for n in networks
    ]
    leg = Legend(ax, handles, [h.get_label() for h in handles], loc=kw.pop("loc", "upper right"),
                 frameon=True, framealpha=0.85, edgecolor="none", **kw)
    ax.add_artist(leg)
    return leg


def variant_legend(ax, variants, *, frozen=True, **kw):
    """Legend for the colours of a column (and the frozen reference)."""
    names = ([FROZEN] if frozen else []) + list(variants)
    handles = [Line2D([], [], color=COLORS[v], lw=2.0, label=LABELS[v]) for v in names]
    kw.setdefault("frameon", True)
    kw.setdefault("framealpha", 0.85)
    kw.setdefault("edgecolor", "none")
    return ax.legend(handles=handles, loc=kw.pop("loc", "best"), **kw)


def label_panels(axes, start="a"):
    """Bold letters in the upper-left corner of every axis (row by row)."""
    for k, ax in enumerate(np.ravel(axes)):
        if not ax.get_visible():
            continue
        ax.text(
            -0.02,
            1.04,
            chr(ord(start) + k),
            transform=ax.transAxes,
            fontweight="bold",
            fontsize=11,
            va="bottom",
            ha="right",
        )


def save(fig, name):
    """Save a figure as PNG under 4_rule_comparison/results/."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    return path


def mean_sd_label(prefix, values):
    """'prefix: mean ± SD' for a legend (3 significant digits)."""
    values = np.asarray(values, dtype=float)
    return f"{prefix}: {np.mean(values):.3g} ± {np.std(values):.2g}"
