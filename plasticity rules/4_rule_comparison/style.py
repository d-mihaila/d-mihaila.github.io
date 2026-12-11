"""One look for every figure of the rule comparison (section 4).

Colour = the rule variant, the same in every figure and notebook. The final set (part 7,
final_figures.ipynb and rule_speed_matching.ipynb), one colour family per rule:

    frozen (no plasticity)                   near-black   #191919
    van Rossum STDP, noise                   dark blue    #184dc0   solid
    van Rossum STDP, no noise                light blue   #7a93e3   dashed
    van Rossum STDP + ADS x100, noise        dark teal    #057d9c   solid
    van Rossum STDP + ADS x100, no noise     light teal   #51c0b5   dashed
    Gütig, lambda x1                         gold         #cdb53a
    Gütig, lambda x2.5                       orange       #dd7519
    Gütig, lambda x5                         brown        #8b3700
    calcium (Graupner & Brunel)              red          #d22a45

Dashed = without van Rossum's noise. The eight colours were checked with the dataviz palette
validator, all pairs, on white: worst colour-blind separation dE 8.7 (red/brown, protan),
worst normal-vision dE 15.3 (orange/gold); lightness and chroma in band. Light blue, light
teal and gold are below 3:1 contrast on white, so every figure has a legend, the two light
ones are dashed, and lines are at least 1.8 pt wide.

Older parts (1-6) use the same keys: "vr", "vr_ads", "gutig", "calcium" keep their family.
Line style = the network where both share a panel: PING solid, COBA dotted. Parameter sweeps
use shades of the variant's colour, light (small value) to dark (large value).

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
VARIANTS = ("vr", "vr_ads", "gutig", "calcium")  # part 4's four plastic variants
# The final set: part 7's runs (final_figures.ipynb) and the bench (rule_speed_matching.ipynb).
FINAL = ("vr", "vr_no_noise", "vr_ads", "vr_ads_no_noise", "gutig", "gutig_x2p5", "gutig_x5", "calcium")
COLORS = {
    FROZEN: "#191919",
    "vr": "#184dc0",  # dark blue: van Rossum STDP with his noise
    "vr_no_noise": "#7a93e3",  # light blue: the same without noise (dashed)
    "vr_ads": "#057d9c",  # dark teal: van Rossum STDP + ADS x100, noise
    "vr_ads_no_noise": "#51c0b5",  # light teal: the same without noise (dashed)
    "gutig": "#cdb53a",  # gold: Gütig, lambda as run (x1)
    "gutig_x2p5": "#dd7519",  # orange: lambda x 2.5
    "gutig_x5": "#8b3700",  # brown: lambda x 5
    "calcium": "#d22a45",  # red
}
LABELS = {
    FROZEN: "frozen",
    "vr": "van Rossum STDP (noise)",
    "vr_no_noise": "van Rossum STDP, no noise",
    "vr_ads": "van Rossum STDP + ADS ×100 (noise)",
    "vr_ads_no_noise": "van Rossum STDP + ADS ×100, no noise",
    "gutig": "Gütig, λ ×1",
    "gutig_x2p5": "Gütig, λ ×2.5",
    "gutig_x5": "Gütig, λ ×5",
    "calcium": "calcium (Graupner–Brunel)",
}
SHORT = {
    FROZEN: "frozen",
    "vr": "vR",
    "vr_no_noise": "vR no noise",
    "vr_ads": "vR+ADS",
    "vr_ads_no_noise": "vR+ADS no noise",
    "gutig": "Gütig ×1",
    "gutig_x2p5": "Gütig ×2.5",
    "gutig_x5": "Gütig ×5",
    "calcium": "calcium",
}
# Line style of each variant: dashed = without van Rossum's noise.
LS = {v: "--" if v.endswith("_no_noise") else "-" for v in (FROZEN, *FINAL)}
# lambda (Gütig) as a multiple of the value as run (matched per pair to van Rossum's STDP x10)
LAMBDA = {"gutig": 1.0, "gutig_x2p5": 2.5, "gutig_x5": 5.0}
# The cache condition behind each final variant (common/trained_networks.CONDITIONS and run_7_steady_state)
CONDITION = {FROZEN: "frozen", "vr": "vr", "vr_no_noise": "vr_no_noise", "vr_ads": "vr_cell",
             "vr_ads_no_noise": "vr_cell_no_noise", "gutig": "gutig", "gutig_x2p5": "gutig_x2p5",
             "gutig_x5": "gutig_x5", "calcium": "calcium"}
# What each final variant is (the numbers are in the notebooks' parameter tables).
SETTINGS = {
    "vr": ("van Rossum et al. 2000", "nearest spike", "σ = 0.015 × √10", "none", "STDP ×10"),
    "vr_no_noise": ("van Rossum et al. 2000", "nearest spike", "none", "none", "STDP ×10"),
    "vr_ads": ("van Rossum et al. 2000", "nearest spike", "σ = 0.015 × √10", "per cell, ×100", "STDP ×10, ADS ×100"),
    "vr_ads_no_noise": ("van Rossum et al. 2000", "nearest spike", "none", "per cell, ×100", "STDP ×10, ADS ×100"),
    "gutig": ("Gütig et al. 2003", "all to all", "none", "none", "λ ×1: per pair = vR STDP ×10"),
    "gutig_x2p5": ("Gütig et al. 2003", "all to all", "none", "none", "λ ×2.5"),
    "gutig_x5": ("Gütig et al. 2003", "all to all", "none", "none", "λ ×5"),
    "calcium": ("Graupner & Brunel 2012", "calcium (no pairs)", "none", "none", "paper speed"),
}
# Part 4b's extra variant: van Rossum STDP + ADS with ADS at 10x (the papers'
# ordering). A darker aqua, so it reads as a kind of STDP + ADS; checked against
# aqua and dark blue (normal-vision and colour-blind separation >= 15).
COLORS["vr_ads_slow"] = "#5e8c7a"  # muted green-grey: not in the final set (drawn dotted)
LABELS["vr_ads_slow"] = "van Rossum: STDP + slow ADS (10×)"
SHORT["vr_ads_slow"] = "vR+ADS 10×"
LS["vr_ads_slow"] = ":"
# Light and dark ends of each variant's ramp (parameter sweeps). The light end
# keeps at least 2:1 contrast on white.
RAMPS = {
    "vr": ("#7a93e3", "#0e2f7a"),
    "vr_ads": ("#51c0b5", "#03485a"),
    "gutig": ("#cdb53a", "#5a2400"),
    "calcium": ("#ee8090", "#7a1428"),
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
    kw = dict(color=COLORS[variant], lw=1.8, ls=LS.get(variant, "-"))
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


# Not in the final set: van Rossum + ADS 10x without noise (part 4d, never run for 50 s), and
# "additive" (purple): his rule with depression c_p per pair (section 3's control,
# rule_speed_matching.ipynb section 11).
COLORS["vr_ads_slow_no_noise"] = "#9bbcaf"
LABELS["vr_ads_slow_no_noise"] = "van Rossum: STDP + ADS 10×, no noise"
SHORT["vr_ads_slow_no_noise"] = "vR+ADS 10× no noise"
LS["vr_ads_slow_no_noise"] = ":"
COLORS["additive"] = "#7b4fa0"
LABELS["additive"] = "additive STDP (van Rossum, depression c_p)"
SHORT["additive"] = "additive STDP"
