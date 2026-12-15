"""Part 5's colours and line styles: one place for every figure (calibration_experiments.ipynb, plot_findings.ipynb).

Colour = the rule:            van Rossum blue, van Rossum + ADS teal, Gütig gold, triplet (hippocampal fit) orange,
                              triplet (visual-cortex fit) magenta, frozen black;
                              calcium (appendix: runs done, not in the calibration any more) red.
Line style = the variant:     w* solid, w_info dotted (round dots); calcium: rate set solid, pair set dotted.
Two calcium references: the paper's cortical set pink (dash-dot), the rate set before its scaling a faded red.
The networks, where they share an axis: PING purple, COBA green, COBA + inhibition brown (no rule uses them). The threshold curve
n(w) of the E cell: black.

    import style as S
    S.apply_theme()
    ax.plot(x, y, **S.kw("vr__w_info"))          # colour, line style, width (dotted: round dots)
    ax.stairs(h, edges, **S.kw("gutig__w_star", patch=True))
    ax.legend(handles=S.handles(["vr__w_star", "vr__w_info"]))

Matplotlib is imported only inside the functions, so parameters.py / run_plasticity.py can import this module
without it.
"""

from __future__ import annotations

COLORS = {
    "frozen": "#191919",  # black
    "vr": "#184dc0",  # blue: van Rossum (no noise), no ADS
    "vr_ads": "#057d9c",  # teal: van Rossum + ADS x10
    "gutig": "#b8961c",  # gold: Gütig lambda x1
    "triplet": "#e8590c",  # orange: Pfister & Gerstner's triplet rule, hippocampal fit (sliding threshold)
    "triplet_vis": "#b5179e",  # magenta: the triplet rule, visual-cortex fit
    "calcium": "#d22a45",  # red: both calcium sets
    "calcium_paper": "#e88a9a",  # pink: the paper's cortical set (a reference, calibration only)
    "calcium_rates_x1": "#e9a0aa",  # faded red: the rate set before its x1.58 scaling (calibration only)
}
NET_COLORS = {"ping": "#6a3d9a", "coba": "#3b8b3b", "coba_inh": "#8c510a"}  # purple, green, brown: the networks
# where they share an axis (coba_inh: COBA with exp171's artificial, PING-calibrated inhibition; networks.py)
NEED_COLOR = "#191919"  # the E cell's threshold curve n(w)
GREY = "#6b6b6b"  # reference lines (w*, w_info, zero)

DOTS = (0, (0.1, 2.0))  # round dots: zero-length dashes with round caps, gaps of 2 line widths
DOTS_SHIFTED = (1.05, (0.1, 2.0))  # the same, half a period later: two dotted curves on one line both show

# variant -> (colour key, line style)
VARIANTS = {
    "frozen": ("frozen", "-"),
    "vr__w_star": ("vr", "-"),
    "vr__w_info": ("vr", ":"),
    "vr_ads__w_star": ("vr_ads", "-"),
    "vr_ads__w_info": ("vr_ads", ":"),
    "gutig__w_star": ("gutig", "-"),
    "gutig__w_info": ("gutig", ":"),
    "triplet_hip__w_star": ("triplet", "-"),
    "triplet_hip__w_info": ("triplet", ":"),
    "triplet_vis__w_star": ("triplet_vis", "-"),
    "triplet__w_star": ("triplet", "-"),  # planned before the matching, never run (visual-cortex fit)
    "triplet__w_info": ("triplet", ":"),
    "calcium_rates": ("calcium", "-"),
    "calcium_fit": ("calcium", ":"),
    "calcium_paper": ("calcium_paper", "-."),
    "calcium_rates_x1": ("calcium_rates_x1", "-"),
}
SHORT = {
    "frozen": "frozen",
    "vr__w_star": "vR · w*",
    "vr__w_info": "vR · w_info",
    "vr_ads__w_star": "vR + ADS ×10 · w*",
    "vr_ads__w_info": "vR + ADS ×10 · w_info",
    "gutig__w_star": "Gütig · w*",
    "gutig__w_info": "Gütig · w_info",
    "triplet_hip__w_star": "triplet (hippocampal) · w*",
    "triplet_hip__w_info": "triplet (hippocampal) · w_info",
    "triplet_vis__w_star": "triplet (visual cortex) · w*",
    "triplet__w_star": "triplet (before matching) · w*",
    "triplet__w_info": "triplet (before matching) · w_info",
    "calcium_rates": "calcium · rate set",
    "calcium_fit": "calcium · pair set",
    "calcium_paper": "calcium · paper's cortical set",
    "calcium_rates_x1": "calcium · rate set before scaling (γ ×1)",
}
FAMILY_LABELS = {
    "vr": "van Rossum, no noise, no ADS",
    "vr_ads": "van Rossum, no noise, + ADS ×10",
    "gutig": "Gütig (alpha_eff = 1.05)",
    "triplet": "triplet, hippocampal fit (Pfister & Gerstner; Wang et al. 2005), sliding threshold",
    "triplet_vis": "triplet, visual-cortex fit (Pfister & Gerstner; Sjöström et al. 2001), sliding threshold",
    "calcium": "calcium (Graupner–Brunel)",
}


def family(variant):
    """The colour key of a variant: 'frozen', 'vr', 'vr_ads', 'gutig', 'calcium', ..."""
    return VARIANTS[variant][0]


def color(variant):
    return COLORS[family(variant)]


def dotted(variant):
    return VARIANTS[variant][1] == ":"


def kw(variant, *, patch=False, shifted=False, **extra):
    """Matplotlib keywords of a variant's curve: colour, line style, width, z-order (no label).

    Dotted variants get round dots, drawn a little wider (patch=True: for stairs / histograms; shifted=True: the
    dots half a period later, so two dotted curves on the same line both show)."""
    key, ls = VARIANTS[variant]
    k = dict(color=COLORS[key], ls=ls, lw=1.4 if variant == "frozen" else 1.8, zorder=1 if variant == "frozen" else 2)
    if ls == ":":
        k.update(ls=DOTS_SHIFTED if shifted else DOTS, lw=2.5)
        k["capstyle" if patch else "dash_capstyle"] = "round"
    k.update(extra)
    return k


def label(variant):
    return SHORT[variant]


def handles(variants, *, lw=2.4, **extra):
    """Legend handles (Line2D) of the variants, in their colours and line styles."""
    from matplotlib.lines import Line2D

    return [Line2D([], [], **kw(v, lw=lw + 0.4 if dotted(v) else lw, **extra), label=SHORT[v]) for v in variants]


def apply_theme():
    """The look of every part-5 figure (fonts, grid, spines)."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "lines.solid_capstyle": "round",
    })


def plain_log_labels(axis, subs=(1.0, 2.0, 5.0)):
    """Log-axis ticks at 1, 2, 5 x 10^k, labelled as plain numbers (axis: ax.xaxis or ax.yaxis)."""
    import matplotlib as mpl

    axis.set_major_locator(mpl.ticker.LogLocator(base=10, subs=subs))
    axis.set_major_formatter(mpl.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    axis.set_minor_formatter(mpl.ticker.NullFormatter())
