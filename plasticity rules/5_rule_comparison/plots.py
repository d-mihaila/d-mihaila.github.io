"""Part 5's figures: the eight plastic runs and the frozen network, 0-200 s, in PING and COBA.

plot_findings.ipynb calls the functions below; the code lives here so the notebook stays short and an open
notebook tab cannot keep an old copy of it. Nothing is simulated. Everything is read from saved runs:

  data/5_rule_comparison/runs/<network>.npz / .json
        the record of each network (run_plasticity.py): activity measures per 1-s block, weight statistics at
        every snapshot, test accuracy at every test, for the frozen network and every variant
  data/5_rule_comparison/runs/cache/full/<network>/<variant>__<a>-<b>s.npz
        the four 50-s pieces of every part-5 run, with every E and I spike (rasters, volley widths)
  data/4_rule_comparison/4_long/cache/ten_digits/<network>/<condition>.npz  (0-50 s) and
  data/4_rule_comparison/7_steady/cache/full/<network>/<condition>__<a>-<b>s.npz  (50-200 s)
        the pieces of the run taken from part 7: vr__w_star = vr_no_noise (vr_ads__w_star ran ADS x100 in part 7, so
        since ADS became x10 on 11 Dec 2026 it runs in part 5)

The volley widths (PING) are computed here from the spikes, with part 6's code (run_6_ping_sharpness.py), once
per 50-s piece; each piece's cycles are kept in data/5_rule_comparison/findings/volleys/ (a few minutes the
first time, then seconds).

Colours and line styles come from style.py (the same in calibration_experiments.ipynb): colour = rule, line
style = target (w* solid, w_info dotted; calcium: rate set solid, pair set dotted). Figures are saved as PNG in
5_rule_comparison/results/findings/.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import data_io as io
import parameters as P
import style as S

NETS = ("ping", "coba")
ORDER = ("vr__w_star", "vr__w_info", "vr_ads__w_star", "vr_ads__w_info", "gutig__w_star", "gutig__w_info",
         "calcium_rates", "calcium_fit")  # rows and legends, rule by rule
ALL = ("frozen", *ORDER)
STDP = ORDER[:6]
FAMILIES = (  # the weight-distribution panels: one per rule, its two variants on one axis
    ("vr", "van Rossum, no noise, no ADS", ("vr__w_star", "vr__w_info")),
    ("vr_ads", f"van Rossum, no noise, + ADS ×{P.K_ADS:g}", ("vr_ads__w_star", "vr_ads__w_info")),
    ("gutig", "Gütig", ("gutig__w_star", "gutig__w_info")),
    ("calcium", "calcium (Graupner–Brunel)", ("calcium_rates", "calcium_fit")),
)
RUNS = io.DATA / "runs"
FIGURES = "findings"  # results/findings/
SEGMENTS_S = ((0, 50), (50, 100), (100, 150), (150, 200))
PART7_CONDITION = {}  # runs taken from part 7: none since the matching (11 Dec 2026) (every rule in the universal form; run_plasticity.REUSE_PART7)
# The triplet variants (parameters.RUN: triplet_hip__w_star, triplet_vis__w_star) are not in ORDER yet: add them once
# their runs exist (style.py has their colours).

BLOCK_S = 1.0  # the record's activity blocks: 5 presentations of 200 ms
SMOOTH_S = 5.0  # solid lines: the median of every 5 blocks
RASTER_MS = 250.0  # the raster window: the last 250 ms of the run
RASTER_E, RASTER_I = 200, 64  # cells drawn: E 0-199, I 0-63 (spike counts and matches use every cell)
MATCH_MS = 0.5  # a plastic spike "on a frozen spike": same cell, within 0.5 ms
VOLLEY_BIN_MS = 0.1  # lag-histogram bin of the volley fits (the simulation step)
VOLLEY_MIN_SPIKES = 20  # fewest E spikes for a cycle to be fitted
VOLLEY_BOOT = 2000
VOLLEY_DIR = io.DATA / "findings" / "volleys"

FROZEN_GREY = "#c9c9c9"  # the frozen network under a raster
I_GREY = "#4d4d4d"  # the plastic network's I cells


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load():
    """The two records: ({network: arrays}, {network: meta})."""
    R, M = {}, {}
    for net in NETS:
        R[net], M[net] = io.load_npz_json(RUNS / net)
        missing = [v for v in ALL if v not in M[net]["variants"]]
        if missing:
            raise FileNotFoundError(f"{net}: the record has no {missing}; run run_plasticity.py --summary-only")
    return R, M


def g(R, net, variant, key, default=None):
    """One array of a record: '<variant>__<key>'."""
    return R[net].get(f"{variant}__{key}", default)


def pieces(net, variant):
    """[(start s, path)] of the four 50-s pieces of one run, with every spike."""
    if variant in PART7_CONDITION:
        c = PART7_CONDITION[variant]
        out = [(0.0, io.PART4_CACHE / net / f"{c}.npz")]
        out += [(float(a), io.PART7 / "cache" / "full" / net / f"{c}__{a}-{b}s.npz") for a, b in SEGMENTS_S[1:]]
    else:
        out = [(float(a), RUNS / "cache" / "full" / net / f"{variant}__{a}-{b}s.npz") for a, b in SEGMENTS_S]
    missing = [str(p) for _, p in out if not p.is_file()]
    if missing:
        raise FileNotFoundError("missing saved pieces: " + ", ".join(missing))
    return out


def five_s(y, block_s=BLOCK_S):
    """The median of every 5 s of 1-s blocks, at the middle of each 5 s."""
    y = np.asarray(y, dtype=float)
    k = int(round(SMOOTH_S / block_s))
    n = len(y) // k
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return (np.arange(n) + 0.5) * SMOOTH_S, np.nanmedian(y[: n * k].reshape(n, k), axis=1)


# ---------------------------------------------------------------------------
# Look
# ---------------------------------------------------------------------------


apply_theme = S.apply_theme
dotted = S.dotted


def kw(variant, **extra):
    """Line keywords of a variant (colour, style, width), without its label: style.kw."""
    return S.kw(variant, **extra)


def handles(variants=ALL, lw=2.4):
    return S.handles(variants, lw=lw)


def panels(nrows, ncols=2, *, height=3.0, width=6.4, sharex=False, titles=True):
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows + 1.0), squeeze=False,
                             constrained_layout=True, sharex=sharex)
    if titles and ncols == len(NETS):
        for c, net in enumerate(NETS):
            axes[0, c].set_title(io.LABELS[net], fontweight="bold", fontsize=11)
    return fig, axes


def label_panels(axes):
    for k, ax in enumerate(np.ravel(axes)):
        if ax.get_visible() and ax.axison:
            ax.text(-0.02, 1.03, chr(ord("a") + k), transform=ax.transAxes, fontweight="bold", fontsize=11,
                    va="bottom", ha="right")


def finish(fig, axes, name, title, *, variants=ALL, ncol=5, xlabel="plasticity time (s)", legend=True):
    if legend:
        fig.legend(handles=handles(variants), loc="outside lower center", ncol=ncol, fontsize=8.5, frameon=False,
                   handlelength=3.2)
    if xlabel:
        for ax in axes[-1]:
            if ax.get_visible() and ax.axison:
                ax.set_xlabel(xlabel)
    label_panels(axes)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    path = io.save_figure(fig, name, folder=FIGURES)
    plt.show()
    return path


# ---------------------------------------------------------------------------
# Figure 0: the colour key
# ---------------------------------------------------------------------------


def runs_table(R, M):
    """Print what each curve is, and where its run comes from."""
    print(f"{'variant':24s}{'colour':>9s}{'line':>8s}   {'PING':>22s}{'COBA':>22s}   source")
    for v in ALL:
        k = kw(v)
        where = M["ping"]["variants"][v]["source"]
        ends = [f"0-{M[n]['variants'][v]['end_s']:g} s" for n in NETS]
        line = "dotted" if dotted(v) else "solid"
        print(f"{S.SHORT[v]:24s}{k['color']:>9s}{line:>8s}   {ends[0]:>22s}{ends[1]:>22s}   {where}")
    for n in NETS:
        print(f"{io.LABELS[n]}: w* = {M[n]['w_star_us']:.4f} uS, w_info = {M[n]['w_info_us']:.4f} uS, "
              f"{M[n]['active_synapses']} existing synapses whose input fires, {M[n]['test_images']} test images")


def colour_key(M):
    fig, ax = plt.subplots(figsize=(12, 3.6), constrained_layout=True)
    ax.axis("off")
    what = {
        "frozen": "no plasticity: the trained network on the same input (the reference)",
        "vr__w_star": "van Rossum et al. 2000, all-to-all, Bi & Poo window, no noise, no ADS; equilibrium w*",
        "vr__w_info": "the same; equilibrium w_info",
        "vr_ads__w_star": f"the same + activity-dependent scaling per cell, ×{P.K_ADS:g}; fixed point w*",
        "vr_ads__w_info": f"the same + ADS ×{P.K_ADS:g}; fixed point w_info",
        "gutig__w_star": "Gütig et al. 2003, all-to-all, the same window at w* (alpha_eff = 1.05); equilibrium w*",
        "gutig__w_info": "the same; equilibrium w_info",
        "calcium_rates": "Graupner & Brunel 2012, rate set: the paper's rate behaviour, pair peak scaled to 3 %",
        "calcium_fit": "Graupner & Brunel 2012, pair set: fitted to the one-pair curve (calibration Figure 5)",
    }
    for i, v in enumerate(ALL):
        y = len(ALL) - i
        ax.plot([0.0, 0.07], [y, y], **kw(v, lw=3.6 if dotted(v) else 3.0), solid_capstyle="butt")
        ax.text(0.085, y, S.SHORT[v], va="center", fontsize=9.5, fontweight="bold")
        ax.text(0.27, y, what[v], va="center", fontsize=8.5)
    w = "   ".join(f"{io.LABELS[n]}: w* = {M[n]['w_star_us']:.4f} µS, w_info = {M[n]['w_info_us']:.4f} µS" for n in NETS)
    ax.text(0.0, 0.1, w, fontsize=8.5, color="#4d4d4d")
    ax.set(xlim=(0, 1.0), ylim=(-0.3, len(ALL) + 0.7))
    ax.set_title("Figure 0 — colour = rule, line style = target (w* solid, w_info dotted; calcium: rate set solid, "
                 "pair set dotted)", fontweight="bold", loc="left")
    io.save_figure(fig, "f0_colour_key", folder=FIGURES)
    plt.show()


# ---------------------------------------------------------------------------
# Figure 1: rasters of the last 250 ms, each variant over the frozen network
# ---------------------------------------------------------------------------


def last_window(net, variant, window_ms=RASTER_MS):
    """Every E (and I) spike in the last window_ms of a run: times (ms from the window's start) and cells."""
    start_s, path = pieces(net, variant)[-1]
    with np.load(path) as d:
        length_ms = len(d["E_counts"]) * float(d["presentation_ms"])
        t0 = length_ms - window_ms
        out = dict(start_s=start_s + t0 / 1000, stop_s=start_s + length_ms / 1000)
        for pop in ("E", "I"):
            if f"{pop}_time_ms" not in d.files:
                continue
            t, c = d[f"{pop}_time_ms"].astype(np.float64), d[f"{pop}_cell"].astype(np.int64)
            keep = t >= t0
            out[pop] = (t[keep] - t0, c[keep])
    return out


def on_frozen(t, c, t0, c0, tol_ms=MATCH_MS):
    """For each spike (t, c): has the same cell a frozen spike within tol_ms?"""
    hit = np.zeros(len(t), dtype=bool)
    for cell in np.unique(c):
        ref = np.sort(t0[c0 == cell])
        mine = c == cell
        if ref.size == 0:
            continue
        x = t[mine]
        i = np.searchsorted(ref, x)
        left = np.abs(x - ref[np.clip(i - 1, 0, ref.size - 1)])
        right = np.abs(ref[np.clip(i, 0, ref.size - 1)] - x)
        hit[mine] = np.minimum(left, right) <= tol_ms
    return hit


def raster_figure(variants=ORDER):
    frozen = {n: last_window(n, "frozen") for n in NETS}
    fig, axes = plt.subplots(len(variants), len(NETS), figsize=(13, 1.55 * len(variants) + 1.2), squeeze=False,
                             constrained_layout=True, sharex=True)
    stats = []
    for c, net in enumerate(NETS):
        f = frozen[net]
        has_i = "I" in f
        top = RASTER_E + (10 + RASTER_I if has_i else 0)
        for r, v in enumerate(variants):
            ax = axes[r, c]
            p = last_window(net, v)
            for pop, base, n_show in (("E", 0, RASTER_E), ("I", RASTER_E + 10, RASTER_I)):
                if pop not in f:
                    continue
                t0, c0 = f[pop]
                m0 = c0 < n_show
                ax.plot(t0[m0] / 1000 + f["start_s"], base + c0[m0], ".", ms=2.6, color=FROZEN_GREY,
                        rasterized=True, zorder=1)
                t, cc = p[pop]
                m = cc < n_show
                ax.plot(t[m] / 1000 + p["start_s"], base + cc[m], ".", ms=1.1,
                        color=kw(v)["color"] if pop == "E" else I_GREY, rasterized=True, zorder=2)
            (te, ce), (te0, ce0) = p["E"], f["E"]
            ratio = len(te) / max(len(te0), 1)
            share = float(on_frozen(te, ce, te0, ce0).mean()) if len(te) else np.nan
            stats.append((net, v, len(te0), len(te), ratio, share))
            ax.text(1.0, 1.02, f"E spikes ×{ratio:.2f} · {100 * share:.0f} % on a frozen spike", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=7.5, color="#4d4d4d")
            ax.text(0.0, 1.02, S.SHORT[v], transform=ax.transAxes, ha="left", va="bottom", fontsize=9,
                    fontweight="bold", color=kw(v)["color"])
            ax.set_ylim(-4, top + 4)
            ax.set_yticks([RASTER_E / 2] + ([RASTER_E + 10 + RASTER_I / 2] if has_i else []))
            ax.set_yticklabels(["E"] + (["I"] if has_i else []))
            ax.grid(False)
        axes[0, c].set_title(io.LABELS[net], fontweight="bold", fontsize=11, pad=16)
        axes[-1, c].set_xlabel("time (s)")
    hs = [Line2D([], [], ls="none", marker="o", ms=5, color=FROZEN_GREY, label="frozen network (underneath)"),
          Line2D([], [], ls="none", marker="o", ms=5, color=I_GREY, label="plastic I cells")]
    hs += [Line2D([], [], ls="none", marker="o", ms=5, color=S.COLORS[fam], label=f"plastic E: {name}")
           for fam, name, _ in FAMILIES]
    fig.legend(handles=hs, loc="outside lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle(f"Figure 1 — the last {RASTER_MS:g} ms of every run ({frozen['ping']['start_s']:g}–"
                 f"{frozen['ping']['stop_s']:g} s): each plastic network over the frozen one", fontsize=12,
                 fontweight="bold")
    io.save_figure(fig, "f1_rasters_last_window", folder=FIGURES)
    plt.show()
    print(f"E spikes in the last {RASTER_MS:g} ms (all cells), and the share of the plastic network's E spikes within "
          f"±{MATCH_MS:g} ms of a frozen spike of the same cell:")
    print(f"{'':24s}" + "".join(f"{io.LABELS[n] + ' ' + k:>18s}" for n in NETS for k in ("E spikes", "on frozen")))
    rows = {(n, v): (ne, s) for n, v, _, ne, _, s in stats}
    print(f"{'frozen':24s}" + "".join(f"{len(frozen[n]['E'][0]):18d}{'':>18s}" for n in NETS))
    for v in variants:
        print(f"{S.SHORT[v]:24s}" + "".join(f"{rows[n, v][0]:18d}{100 * rows[n, v][1]:17.0f}%" for n in NETS))


# ---------------------------------------------------------------------------
# Figure 2: the weights over time
# ---------------------------------------------------------------------------


def weights_over_time(R, M):
    rows = (  # key, transform, label, log axis
        ("w_rel_abs_change", "pct", "distance from trained\n(% of trained mean, log)", True),
        ("target_distance", "pct", "distance from the target\n(% of w_t; STDP only, log)", True),
        ("w_speed", "pct", "speed\n(% of w* per s, log)", True),
        ("pull_b", "raw", "pull b\n(−1: trained pattern gone)", False),
        ("w_mean", "ratio", "mean weight\n(× trained, log)", True),
    )
    fig, ax = panels(len(rows), height=2.45, sharex=True)
    for c, net in enumerate(NETS):
        for v in ORDER:
            t = g(R, net, v, "snap_t_s")
            for r, (key, how, _, log) in enumerate(rows):
                if key == "target_distance" and v not in STDP:
                    continue  # calcium has no target weight
                y = np.asarray(g(R, net, v, key), dtype=float)
                y = 100 * y if how == "pct" else (y / y[0] if how == "ratio" else y)
                if log:
                    y = np.where(y > 0, y, np.nan)  # 0 at 0 s has no place on a log axis
                ax[r, c].plot(t, y, **kw(v))
        ax[3, c].axhline(-1, color="#9c9c9c", lw=1, ls="--")
        ax[3, c].axhline(0, color=S.COLORS["frozen"], lw=1)
        ax[4, c].axhline(1, color=S.COLORS["frozen"], lw=1)
        for r, (_, _, _, log) in enumerate(rows):
            if log:
                ax[r, c].set_yscale("log")
                S.plain_log_labels(ax[r, c].yaxis)
    for r, (_, _, label, _) in enumerate(rows):
        ax[r, 0].set_ylabel(label)
    finish(fig, ax, "f2_weights_over_time", "Figure 2 — the X→E weights over 200 s: how far they move, whether they "
           "reach the rule's target, how fast they still move, the trained pattern (b) and the mean", variants=ORDER,
           ncol=4)
    print(f"{'at 200 s':24s}" + "".join(f"{io.LABELS[n] + ' ' + k:>15s}" for n in NETS
                                       for k in ("dist. %", "target %", "pull b", "mean %")))
    for v in ORDER:
        vals = []
        for n in NETS:
            m = g(R, n, v, "w_mean")
            vals += [100 * g(R, n, v, "w_rel_abs_change")[-1],
                     100 * g(R, n, v, "target_distance")[-1] if v in STDP else np.nan,
                     g(R, n, v, "pull_b")[-1], 100 * (m[-1] / m[0] - 1)]
        print(f"{S.SHORT[v]:24s}" + "".join(f"{x:15.2f}" for x in vals))


# ---------------------------------------------------------------------------
# Figure 3: the weight distributions, trained and at the end
# ---------------------------------------------------------------------------


def existing_synapses(net):
    """Number of existing X -> E synapses (trained weight > 0)."""
    with np.load(RUNS / "weights" / f"{net}__{ORDER[0]}.npz") as d:
        return int((d["w_0s"] > 0).sum())


def weight_distributions(R, M, at_s=200.0):
    fig, ax = panels(len(FAMILIES), height=2.6)
    outside = {}
    for c, net in enumerate(NETS):
        edges = R[net]["weight_edges_log"]
        h0 = g(R, net, ORDER[0], "w_hist_log")[0].astype(float)  # the trained weights (snapshot 0, same for all)
        n0 = existing_synapses(net)  # shares are of every existing synapse, inside the axis' range or not
        outside[net, "trained"] = 100 * (1 - h0.sum() / n0)
        for r, (fam, title, variants) in enumerate(FAMILIES):
            a = ax[r, c]
            a.stairs(100 * h0 / n0, edges, color="#bdbdbd", fill=True, alpha=0.55, lw=0, zorder=0)
            a.stairs(100 * h0 / n0, edges, color=S.COLORS["frozen"], lw=1.1, zorder=1)
            for v in variants:
                t = g(R, net, v, "snap_t_s")
                i = int(np.argmin(np.abs(t - at_s)))
                h = g(R, net, v, "w_hist_log")[i].astype(float)
                a.stairs(100 * h / n0, edges, **kw(v, patch=True))
                outside[net, v] = 100 * (1 - h.sum() / n0)
            ws, wi = M[net]["w_star_us"], M[net]["w_info_us"]
            a.axvline(ws, color="#6b6b6b", lw=1.0, ls="-", zorder=0)
            a.axvline(wi, color="#6b6b6b", lw=1.2, ls=":", zorder=0)
            a.set_xscale("log")
            a.set_xlim(1e-5, 1.0)
            a.text(0.01, 0.97, title, transform=a.transAxes, ha="left", va="top", fontsize=9, fontweight="bold",
                   color=S.COLORS[fam])
            a.legend(handles=[Patch(facecolor="#bdbdbd", edgecolor=S.COLORS["frozen"], label="trained (0 s)")]
                     + [Line2D([], [], **kw(v, lw=2.8 if dotted(v) else 2.2), label=f"{S.SHORT[v]}, {at_s:g} s")
                        for v in variants]
                     + [Line2D([], [], color="#6b6b6b", lw=1.0, label=f"w* = {ws:.4f} µS"),
                        Line2D([], [], color="#6b6b6b", lw=1.2, ls=":", label=f"w_info = {wi:.4f} µS")],
                     loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=7.5, handlelength=2.6)
            a.set_ylabel("synapses (%)")
        ax[-1, c].set_xlabel("weight (µS, log)")
    finish(fig, ax, "f3_weight_distributions", f"Figure 3 — the X→E weights, trained (grey) and at {at_s:g} s: "
           "w* solid, w_info dotted (calcium: rate set solid, pair set dotted)", legend=False, xlabel=None)
    print(f"existing synapses: median weight (µS) and the share outside the axis (< 1e-5 or > 1 µS), at {at_s:g} s")
    print(f"{'':24s}" + "".join(f"{io.LABELS[n] + ' ' + k:>17s}" for n in NETS for k in ("median µS", "outside %")))
    print(f"{'trained (0 s)':24s}" + "".join(f"{g(R, n, ORDER[0], 'w_median')[0]:17.5f}{outside[n, 'trained']:17.2f}"
                                             for n in NETS))
    for v in ORDER:
        row = ""
        for n in NETS:
            i = int(np.argmin(np.abs(g(R, n, v, "snap_t_s") - at_s)))
            row += f"{g(R, n, v, 'w_median')[i]:17.5f}{outside[n, v]:17.2f}"
        print(f"{S.SHORT[v]:24s}" + row)


# ---------------------------------------------------------------------------
# Figures 4, 6, 7: activity per 1-s block
# ---------------------------------------------------------------------------


def draw_blocks(row, R, key, *, delta=False, variants=ALL, scale=1.0):
    """1-s blocks faint, the median of every 5 s solid; delta: minus the frozen network, block by block."""
    for ax, net in zip(row, NETS):
        f = scale * np.asarray(g(R, net, "frozen", key), dtype=float)
        for v in variants:
            if delta and v == "frozen":
                continue
            y = scale * np.asarray(g(R, net, v, key), dtype=float)
            if delta:
                y = y - f[: len(y)]
            t = (np.arange(len(y)) + 0.5) * BLOCK_S
            ax.plot(t, y, color=kw(v)["color"], lw=0.5, alpha=0.13, zorder=0)
            ax.plot(*five_s(y), **kw(v))
        if delta:
            ax.axhline(0, color=S.COLORS["frozen"], lw=1)


def block_figure(R, key, name, title, ylabel, delta_label, *, scale=1.0):
    fig, ax = panels(2, height=3.0)
    draw_blocks(ax[0], R, key, scale=scale)
    draw_blocks(ax[1], R, key, delta=True, scale=scale)
    for c in range(2):
        ax[0, c].set_ylabel(ylabel)
        ax[1, c].set_ylabel(delta_label)
    finish(fig, ax, name, title)
    end_table(R, key, scale=scale)


def end_table(R, key, *, scale=1.0):
    """The median over the first and the last 5 s of a block measure, and the last 5 s minus frozen."""
    print(f"{'':24s}" + "".join(f"{io.LABELS[n] + ' ' + k:>17s}" for n in NETS
                                for k in ("0-5 s", "195-200 s", "− frozen")))
    for v in ALL:
        vals = []
        for n in NETS:
            y = scale * np.asarray(g(R, n, v, key), dtype=float)
            f = scale * np.asarray(g(R, n, "frozen", key), dtype=float)
            vals += [np.nanmedian(y[:5]), np.nanmedian(y[-5:]), np.nanmedian(y[-5:] - f[-5:])]
        print(f"{S.SHORT[v]:24s}" + "".join(f"{x:17.3f}" for x in vals))


# ---------------------------------------------------------------------------
# Figure 5: the width of the gamma volleys (PING)
# ---------------------------------------------------------------------------


def _r6():
    if str(io.PART4_CODE) not in sys.path:
        sys.path.insert(0, str(io.PART4_CODE))
    import run_6_ping_sharpness as r6

    return r6


def _piece_key(job):
    path, start_s, _, bin_ms, min_spikes = job
    path = Path(path)
    return dict(source=path.relative_to(io.FOLDER).as_posix(), start_s=start_s, size=path.stat().st_size,
                bin_ms=bin_ms, min_spikes=min_spikes, version="part5-volleys/v1")


def _cached_cycles(job):
    """The saved cycles of one piece, or None if not saved (or saved with other settings)."""
    cache = Path(job[2])
    meta = cache.with_suffix(".json")
    if cache.is_file() and meta.is_file() and json.loads(meta.read_text()) == _piece_key(job):
        with np.load(cache) as d:
            return {k: d[k] for k in d.files}
    return None


def _piece_cycles(job):
    """Per-cycle arrays of one 50-s piece (cached; runs in a worker)."""
    path, start_s, cache, bin_ms, min_spikes = job
    path, cache = Path(path), Path(cache)
    saved = _cached_cycles(job)
    if saved is not None:
        return saved, 0.0
    key, meta = _piece_key(job), cache.with_suffix(".json")
    tick = time.perf_counter()
    with np.load(path) as d:
        run = {"E_time_ms": d["E_time_ms"], "I_time_ms": d["I_time_ms"]}
    c = _r6().sharpness(run, bin_ms, min_spikes)
    keep = np.arange(len(c["cycle_t_ms"])) > 0  # the first cycle of a piece has no burst before it (restart)
    c = {k: v[keep] for k, v in c.items()}
    c["cycle_t_ms"] = c["cycle_t_ms"] + 1000.0 * start_s
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **c)
    meta.write_text(json.dumps(key))
    return c, time.perf_counter() - tick


def volley_cycles(variants=ALL, *, workers=None, budget_s=None, net="ping"):
    """{variant: per-cycle arrays over 0-200 s} (t_ms, length_ms, n_e, sigma_ms, ...). Computes the pieces that
    are not cached yet, side by side (workers; default: the CPU count, at most 8). budget_s: stop starting new
    pieces after about that long (then call again)."""
    jobs = [(str(p), s, str(VOLLEY_DIR / f"{v}__{s:g}s.npz"), VOLLEY_BIN_MS, VOLLEY_MIN_SPIKES)
            for v in variants for s, p in pieces(net, v)]
    results, todo, tick = {}, [], time.perf_counter()
    for job in jobs:
        saved = _cached_cycles(job)
        if saved is None:
            todo.append(job)
        else:
            results[job[2]] = saved
    if todo:
        n = workers or min(8, os.cpu_count() or 1)
        print(f"volley widths: {len(todo)} of {len(jobs)} pieces to fit ({n} side by side; a minute or two each)...",
              flush=True)
        if n > 1 and budget_s is None:
            with ProcessPoolExecutor(max_workers=n) as pool:
                futures = {pool.submit(_piece_cycles, j): j for j in todo}
                for k, f in enumerate(as_completed(futures), 1):
                    results[futures[f][2]], sec = f.result()
                    print(f"  {k}/{len(todo)} {Path(futures[f][2]).stem}: {sec:.0f} s", flush=True)
        else:
            for k, j in enumerate(todo, 1):
                if budget_s is not None and time.perf_counter() - tick > budget_s:
                    print(f"  stopped after {budget_s:g} s: call again to continue")
                    return None
                results[j[2]], sec = _piece_cycles(j)
                print(f"  {k}/{len(todo)} {Path(j[2]).stem}: {sec:.0f} s", flush=True)
    out = {}
    for v in variants:
        parts = [results[str(VOLLEY_DIR / f"{v}__{s:g}s.npz")] for s, _ in pieces(net, v)]
        out[v] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return out


def per_block(t_ms, values, block_ms, n, stat=np.nanmedian):
    idx = np.floor(np.asarray(t_ms) / block_ms).astype(int)
    out = np.full(n, np.nan)
    for k in range(n):
        sel = values[(idx == k) & ~np.isnan(values)]
        if sel.size:
            out[k] = stat(sel)
    return out


def volley_summary(cyc, *, end_s=200.0, seed=7000):
    """Per variant: median sigma per 1-s block, fitted cycles per s per block, and the difference of the medians
    from the frozen network per 5-s window with a 95 % bootstrap interval (cycles resampled)."""
    rng = np.random.default_rng(seed)
    nb, nw = int(end_s / BLOCK_S), int(end_s / SMOOTH_S)
    out = {}
    f = cyc["frozen"]
    fw = np.floor(f["cycle_t_ms"] / (1000 * SMOOTH_S)).astype(int)
    for v, c in cyc.items():
        s = c["cycle_sigma_ms"]
        fitted = ~np.isnan(s)
        res = dict(block_sigma=per_block(c["cycle_t_ms"], s, 1000 * BLOCK_S, nb),
                   block_cycles=per_block(c["cycle_t_ms"][fitted], np.ones(fitted.sum()), 1000 * BLOCK_S, nb,
                                          stat=np.sum) / BLOCK_S,
                   all_cycles=per_block(c["cycle_t_ms"], np.ones(len(s)), 1000 * BLOCK_S, nb, stat=np.sum) / BLOCK_S)
        if v != "frozen":
            vw = np.floor(c["cycle_t_ms"] / (1000 * SMOOTH_S)).astype(int)
            d, lo, hi = np.full(nw, np.nan), np.full(nw, np.nan), np.full(nw, np.nan)
            for k in range(nw):
                a, b = s[vw == k], f["cycle_sigma_ms"][fw == k]
                a, b = a[~np.isnan(a)], b[~np.isnan(b)]
                if a.size < 5 or b.size < 5:
                    continue
                d[k] = np.median(a) - np.median(b)
                da = np.median(rng.choice(a, (VOLLEY_BOOT, a.size)), axis=1)
                db = np.median(rng.choice(b, (VOLLEY_BOOT, b.size)), axis=1)
                lo[k], hi[k] = np.percentile(da - db, [2.5, 97.5])
            res.update(window_delta=d, window_lo=lo, window_hi=hi)
        out[v] = res
    return out


def volley_figure(cyc):
    vs = volley_summary(cyc)
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.9), constrained_layout=True, squeeze=False)
    tw = (np.arange(int(200 / SMOOTH_S)) + 0.5) * SMOOTH_S
    for v in ALL:
        y = vs[v]["block_sigma"]
        ax[0, 0].plot((np.arange(len(y)) + 0.5) * BLOCK_S, y, color=kw(v)["color"], lw=0.5, alpha=0.13, zorder=0)
        ax[0, 0].plot(*five_s(y), **kw(v))
        ax[0, 2].plot(*five_s(vs[v]["all_cycles"]), **kw(v))
        if v != "frozen":
            ax[0, 1].fill_between(tw, vs[v]["window_lo"], vs[v]["window_hi"], color=kw(v)["color"], alpha=0.10, lw=0)
            ax[0, 1].plot(tw, vs[v]["window_delta"], **kw(v))
    ax[0, 1].axhline(0, color=S.COLORS["frozen"], lw=1)
    ax[0, 0].set_ylabel("volley width σ (ms)\nmedian over cycles")
    ax[0, 1].set_ylabel("σ − frozen σ (ms)\nper 5 s, 95 % bootstrap")
    ax[0, 2].set_ylabel("gamma cycles per s\n(I bursts)")
    for a in ax[0]:
        a.set_title("PING", fontweight="bold", fontsize=11, loc="left")
    finish(fig, ax, "f5_volley_width_ping", "Figure 5 — the width of PING's gamma volleys (smaller σ = sharper) "
           "and the gamma frequency; COBA has no I cells and no volleys")
    print(f"{'PING':24s}{'σ 0-5 s':>11s}{'σ 195-200 s':>13s}{'Δσ 195-200 s':>14s}{'95 % interval':>20s}"
          f"{'cycles/s':>10s}{'fitted %':>10s}")
    for v in ALL:
        r = vs[v]
        y = r["block_sigma"]
        d = f"{r['window_delta'][-1]:+14.3f}" if v != "frozen" else f"{'':14s}"
        ci = f"[{r['window_lo'][-1]:+.3f}, {r['window_hi'][-1]:+.3f}]" if v != "frozen" else ""
        c = cyc[v]
        late = c["cycle_t_ms"] >= 195_000
        print(f"{S.SHORT[v]:24s}{np.nanmedian(y[:5]):11.3f}{np.nanmedian(y[-5:]):13.3f}{d}{ci:>20s}"
              f"{np.mean(r['all_cycles'][-5:]):10.1f}{100 * np.mean(~np.isnan(c['cycle_sigma_ms'][late])):10.0f}")


# ---------------------------------------------------------------------------
# Figure 8: accuracy
# ---------------------------------------------------------------------------


def accuracy_figure(R, M):
    fig, ax = panels(1, height=3.6)
    for c, net in enumerate(NETS):
        trained = g(R, net, ORDER[0], "acc")[0]
        ax[0, c].axhline(trained, color=S.COLORS["frozen"], lw=1.4, zorder=1)
        for v in ORDER:
            ax[0, c].plot(g(R, net, v, "acc_t_s"), g(R, net, v, "acc"), marker="o", ms=3, **kw(v))
        ax[0, c].set_ylabel("test accuracy (%)")
        ax[0, c].set_title(f"{io.LABELS[net]} — black: trained (= frozen), {trained:.1f} %", fontweight="bold",
                           fontsize=11)
    finish(fig, ax, "f8_accuracy", "Figure 8 — test accuracy of the current X→E weights (frozen copy, "
           f"{M['ping']['test_images']} MNIST test images)")
    print(f"{'accuracy (%)':24s}" + "".join(f"{io.LABELS[n] + ' ' + k:>16s}" for n in NETS
                                           for k in ("50 s", "100 s", "200 s", "Δ trained")))
    for v in ORDER:
        vals = []
        for n in NETS:
            t, a = g(R, n, v, "acc_t_s"), g(R, n, v, "acc")
            at = {s: a[int(np.argmin(np.abs(t - s)))] for s in (50, 100, 200)}
            vals += [at[50], at[100], at[200], at[200] - a[0]]
        print(f"{S.SHORT[v]:24s}" + "".join(f"{x:16.1f}" for x in vals))


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def summary_table(R, M, cyc=None):
    """One line per variant and network: the state at 200 s against the trained / frozen network."""
    vs = volley_summary(cyc) if cyc is not None else None
    cols = ("acc %", "Δacc pp", "E rate Hz", "Δrate Hz", "rhythm", "ISI CV", "pull b", "dist %", "target %", "Δσ ms")
    for n in NETS:
        print(f"{io.LABELS[n]} at 200 s (activity: median of the last 5 s; Δ: against the trained / frozen network)")
        print(f"{'':24s}" + "".join(f"{k:>10s}" for k in cols))
        for v in ALL:
            last = lambda key: float(np.nanmedian(np.asarray(g(R, n, v, key), float)[-5:]))  # noqa: E731
            flast = lambda key: float(np.nanmedian(np.asarray(g(R, n, "frozen", key), float)[-5:]))  # noqa: E731
            if v == "frozen":
                acc = g(R, n, ORDER[0], "acc")[0]
                vals = [acc, 0.0, last("block_E_rate_hz"), 0.0, last("block_E_rhythm_contrast"),
                        last("block_E_isi_cv_mean"), 0.0, 0.0, np.nan, 0.0 if (vs is not None and n == "ping") else np.nan]
            else:
                a = g(R, n, v, "acc")
                vals = [a[-1], a[-1] - a[0], last("block_E_rate_hz"), last("block_E_rate_hz") - flast("block_E_rate_hz"),
                        last("block_E_rhythm_contrast"), last("block_E_isi_cv_mean"), g(R, n, v, "pull_b")[-1],
                        100 * g(R, n, v, "w_rel_abs_change")[-1],
                        100 * g(R, n, v, "target_distance")[-1] if v in STDP else np.nan,
                        vs[v]["window_delta"][-1] if (vs is not None and n == "ping") else np.nan]
            print(f"{S.SHORT[v]:24s}" + "".join(f"{x:10.2f}" if np.isfinite(x) else f"{'—':>10s}" for x in vals))
        print()


# ---------------------------------------------------------------------------
# Introduction: the two networks, and the frozen (trained) networks' activity
# ---------------------------------------------------------------------------

POP_COLORS = {"X": "#eef3f7", "E": "#f3f1ec", "I": "#f3f1ec", "R": "#f3f1ec"}
I_RED = "#b2182b"  # I cells in the introduction raster


def network_scheme():
    """The two classifiers, with the size of every population and the X -> E connectivity of the trained weights."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    sizes = {n: io.load_protocol(n) for n in NETS}
    density = {}
    for n in NETS:
        with np.load(RUNS / "weights" / f"{n}__{ORDER[0]}.npz") as d:
            density[n] = float((d["w_0s"] > 0).mean())
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.6), constrained_layout=True)
    box = dict(w=2.6, h=1.5)
    for ax, n in zip(axes, NETS):
        p = sizes[n]
        pops = {"X": (0.0, 2.0, "INPUT", "Poisson spikes", p["n_input"], "784 pixels × 25 Hz"),
                "E": (4.2, 2.0, "POPULATION", "excitatory neurons", p["n_e"], "conductance LIF"),
                "R": (8.4, 2.0, "POPULATION", "class readout", 10, "one per digit")}
        if p["n_i"] > 0:
            pops["I"] = (4.2, -0.6, "POPULATION", "inhibitory neurons", p["n_i"], "conductance LIF")
        for name, (x, y, kind, what, size, note) in pops.items():
            ax.add_patch(FancyBboxPatch((x, y), box["w"], box["h"], boxstyle="square,pad=0", fc=POP_COLORS[name],
                                        ec="#8a8a8a", lw=1.0))
            cx = x + box["w"] / 2
            ax.text(cx, y + 1.27, kind, ha="center", fontsize=8.5, color="#6b6b6b")
            ax.text(cx, y + 0.98, f"{name}   N = {size}", ha="center", fontsize=12, fontweight="bold")
            ax.text(cx, y + 0.62, what, ha="center", fontsize=10)
            ax.text(cx, y + 0.28, note, ha="center", fontsize=8, color="#6b6b6b")

        def arrow(a, b, label, color="#333333", style="-|>", ls="-", off=(0, 0.18)):
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=14, color=color, lw=1.4, ls=ls))
            ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], label, ha="center", fontsize=9.5,
                    style="italic", color=color)

        arrow((2.6, 2.75), (4.2, 2.75), f"$W_{{E,X}}$\n{100 * density[n]:.0f} % of 784×{p['n_e']}", off=(0, 0.15))
        arrow((6.8, 2.75), (8.4, 2.75), "$W_{R,E}$", color="#6b7c8c")
        if "I" in pops:
            arrow((5.0, 2.0), (5.0, 0.9), "$W_{I,E}$", off=(-0.45, 0))
            arrow((6.0, 0.9), (6.0, 2.0), "$W_{E,I}$", color=I_RED, style="-[", off=(0.45, 0))
        ax.set(xlim=(-0.2, 11.2), ylim=(-0.9 if "I" in pops else 1.0, 3.8))
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{io.LABELS[n]} classifier: {p['n_input'] + p['n_e'] + p['n_i'] + 10} units"
                     + ("" if p["n_i"] else " (no I population)"), loc="left", fontsize=13, fontweight="bold")
    fig.suptitle("Figure A — the two trained networks (rate penalty 25 Hz, seed 42); the X→E weights are the plastic ones",
                 fontsize=12, fontweight="bold")
    io.save_figure(fig, "fA_network_scheme", folder=FIGURES)
    plt.show()
    for n in NETS:
        p = sizes[n]
        print(f"{io.LABELS[n]}: X {p['n_input']}, E {p['n_e']}, I {p['n_i']}, readout 10; "
              f"W_E,X: {100 * density[n]:.1f} % of the 784 × {p['n_e']} synapses exist")


def frozen_raster(presentation=5):
    """Every E (and I) spike of the frozen, trained networks during one 200-ms presentation of the stream."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), constrained_layout=True, squeeze=False)
    for ax, net in zip(axes[0], NETS):
        start_s, path = pieces(net, "frozen")[0]
        with np.load(path) as d:
            pres_ms = float(d["presentation_ms"])
            t0, t1 = presentation * pres_ms, (presentation + 1) * pres_ms
            label = int(d["labels"][presentation])
            spikes = {}
            for pop in ("E", "I"):
                if f"{pop}_time_ms" in d.files:
                    t, c = d[f"{pop}_time_ms"].astype(float), d[f"{pop}_cell"].astype(int)
                    keep = (t >= t0) & (t < t1)
                    spikes[pop] = (t[keep] - t0, c[keep])
        n_e = io.load_protocol(net)["n_e"]
        te, ce = spikes["E"]
        ax.plot(te, ce, ".", ms=1.2, color="#191919", rasterized=True)
        ticks, names = [n_e / 2], ["E"]
        title = f"{io.LABELS[net]}: E {len(te) / n_e / (pres_ms / 1000):.1f} Hz"
        if "I" in spikes:
            ti, ci = spikes["I"]
            n_i = io.load_protocol(net)["n_i"]
            ax.plot(ti, n_e + 20 + ci, ".", ms=1.2, color=I_RED, rasterized=True)
            ticks.append(n_e + 20 + n_i / 2)
            names.append("I")
            title += f", I {len(ti) / n_i / (pres_ms / 1000):.1f} Hz"
        else:
            title += " (no I cells)"
        ax.set_yticks(ticks, names)
        ax.set(xlim=(0, pres_ms), xlabel="time in the presentation (ms)")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        ax.grid(False)
    fig.suptitle(f"Figure B — the frozen, trained networks: every spike during one presentation (digit {label}, "
                 f"{t0 / 1000:g}–{t1 / 1000:g} s of the stream)", fontsize=12, fontweight="bold")
    io.save_figure(fig, "fB_frozen_raster", folder=FIGURES)
    plt.show()


# ---------------------------------------------------------------------------
# Figure 3b: the weight distributions over time, one panel per variant
# ---------------------------------------------------------------------------


def _shade(color, amount):
    """Mix a colour with white (0 = the colour, 1 = white)."""
    from matplotlib.colors import to_hex, to_rgb

    rgb = np.array(to_rgb(color))
    return to_hex(rgb + (1 - rgb) * amount)


def weight_distributions_over_time(R, M, net, times_s=(50, 100, 150, 200), shades=(0.7, 0.5, 0.25, 0.0)):
    """One panel per variant: the trained weights (grey) and the weights at each time, light (early) to dark (late)."""
    edges = R[net]["weight_edges_log"]
    n0 = existing_synapses(net)
    h0 = g(R, net, ORDER[0], "w_hist_log")[0].astype(float)
    fig, axes = plt.subplots(4, 2, figsize=(14, 12.5), sharex=True, sharey=True, constrained_layout=True)
    for ax, v in zip(axes.T.ravel(), ORDER):
        ax.stairs(100 * h0 / n0, edges, color="#bdbdbd", fill=True, alpha=0.55, lw=0, zorder=0)
        ax.stairs(100 * h0 / n0, edges, color=S.COLORS["frozen"], lw=1.1, zorder=1, label="trained (= frozen)")
        t = g(R, net, v, "snap_t_s")
        for ts, a in zip(times_s, shades):
            i = int(np.argmin(np.abs(t - ts)))
            h = g(R, net, v, "w_hist_log")[i].astype(float)
            ax.stairs(100 * h / n0, edges, color=_shade(S.color(v), a), lw=1.8, zorder=2 + ts / 1000,  # solid: one variant per panel
                      label=f"{t[i]:g} s")
        ax.axvline(M[net]["w_star_us"], color=S.GREY, lw=1.0, zorder=0)
        ax.axvline(M[net]["w_info_us"], color=S.GREY, lw=1.2, ls=":", zorder=0)
        ax.set_xscale("log")
        ax.set_xlim(1e-5, 1.0)
        ax.text(0.01, 0.97, S.SHORT[v], transform=ax.transAxes, ha="left", va="top", fontsize=10, fontweight="bold",
                color=S.color(v))
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=7.5, handlelength=2.6)
    for ax in axes[:, 0]:
        ax.set_ylabel("synapses (%)")
    for ax in axes[-1]:
        ax.set_xlabel("weight (µS, log)")
    fig.suptitle(f"Figure 3b — {io.LABELS[net]}: the X→E weights at {', '.join(f'{x:g}' for x in times_s)} s "
                 f"(light → dark) over the trained ones (grey); vertical: w* (solid), w_info (dotted)",
                 fontsize=12, fontweight="bold")
    io.save_figure(fig, f"f3b_weights_over_time_{net}", folder=FIGURES)
    plt.show()


# ===========================================================================
# Part 2 — why the accuracy was kept or lost (Figures 9-11)
# ===========================================================================

SHORTER = {"vr__w_star": "vR w*", "vr__w_info": "vR w_info", "vr_ads__w_star": "vR+ADS w*",
           "vr_ads__w_info": "vR+ADS w_info", "gutig__w_star": "Gütig w*", "gutig__w_info": "Gütig w_info",
           "calcium_rates": "Ca rate", "calcium_fit": "Ca pair", "frozen": "frozen"}


def mechanism_measures(R, M, at_s=200.0):
    """Per network and variant, over the E cells that fire in the frozen network (> 1 Hz):

    tuning  per cell: the correlation, over the 10 digit-mean images, of its input drive sum_i w_ij x_i with the
            trained weights and with the weights at at_s (1: the cell still prefers the same digits)
    scale   per cell: mean of its incoming weights at at_s / trained (over its synapses whose input ever fires)
    shape   per cell: mean |w / scale - w_trained| / mean w_trained: what changed beyond the cell's own scale
    rate_error  the record's mean |cell rate - its frozen rate| / mean frozen rate, all 1024 E cells, last 5 s
    acc     test accuracy at at_s (acc0: trained)
    """
    pix, lab = P.mnist()
    X = np.stack([pix[lab == d].mean(axis=0) for d in range(10)]).astype(np.float64)
    rmean = P.mean_pixel_rates()
    out = {}
    for net in NETS:
        A = P.active_cells(net)
        cells = np.flatnonzero(A)
        for v in ORDER:
            with np.load(RUNS / "weights" / f"{net}__{v}.npz") as d:
                w0, w1 = d["w_0s"].astype(np.float64), d[f"w_{at_s:g}s"].astype(np.float64)
            d0, d1 = X @ w0[:, cells], X @ w1[:, cells]
            d0c, d1c = d0 - d0.mean(axis=0), d1 - d1.mean(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                tuning = (d0c * d1c).sum(axis=0) / np.sqrt((d0c ** 2).sum(axis=0) * (d1c ** 2).sum(axis=0))
            m = (w0 > 0) & (rmean > 0)[:, None]
            scale, shape = [], []
            for j in cells:
                k = m[:, j]
                if k.sum() < 10:
                    continue
                a, b = w0[k, j], w1[k, j]
                s = b.mean() / a.mean()
                scale.append(s)
                shape.append(np.abs(b / s - a).mean() / a.mean())
            t_acc, acc = g(R, net, v, "acc_t_s"), g(R, net, v, "acc")
            out[net, v] = dict(tuning=tuning[np.isfinite(tuning)], scale=np.array(scale), shape=np.array(shape),
                               rate_error=float(g(R, net, v, "cell_rate_error")[-1]),
                               acc=float(acc[int(np.argmin(np.abs(t_acc - at_s)))]), acc0=float(acc[0]))
        out[net, "frozen"] = dict(rate_error=float(g(R, net, "frozen", "cell_rate_error")[-1]),
                                  acc=float(g(R, net, ORDER[0], "acc")[0]))
    return out


def _boxes(ax, data, variants):
    """One box per variant: w* / rate set filled (light shade), w_info / pair set white with a dotted edge."""
    pos = np.arange(len(variants))
    bp = ax.boxplot([data[v] for v in variants], positions=pos, widths=0.62, patch_artist=True, showfliers=False,
                    whis=(10, 90), medianprops=dict(lw=2.0))
    for k, v in enumerate(variants):
        c, dot = S.color(v), S.dotted(v)
        bp["boxes"][k].set(facecolor="white" if dot else _shade(c, 0.6), edgecolor=c, lw=1.6, ls=":" if dot else "-")
        bp["medians"][k].set(color=c)
        for part in ("whiskers", "caps"):
            for line in bp[part][2 * k: 2 * k + 2]:
                line.set(color=c, lw=1.2, ls=":" if dot else "-")
    ax.set_xticks(pos, [SHORTER[v] for v in variants], rotation=35, ha="right", fontsize=8)
    ax.grid(axis="x", visible=False)


def mechanism_figure(MM):
    """Figure 9: per E cell that fires: tuning kept, the cell's scale, and the change beyond its scale."""
    fig, ax = panels(3, height=3.2)
    for c, net in enumerate(NETS):
        _boxes(ax[0, c], {v: MM[net, v]["tuning"] for v in ORDER}, ORDER)
        ax[0, c].axhline(1, color=S.GREY, lw=1)
        _boxes(ax[1, c], {v: MM[net, v]["scale"] for v in ORDER}, ORDER)
        ax[1, c].set_yscale("log")
        S.plain_log_labels(ax[1, c].yaxis)
        ax[1, c].axhline(1, color=S.GREY, lw=1)
        _boxes(ax[2, c], {v: 100 * MM[net, v]["shape"] for v in ORDER}, ORDER)
        ax[2, c].axhline(0, color=S.GREY, lw=1)
    ax[0, 0].set_ylabel("tuning kept\n(corr. of the digit drive,\ntrained vs 200 s)")
    ax[1, 0].set_ylabel("the cell's scale\n(mean w at 200 s / trained, log)")
    ax[2, 0].set_ylabel("change beyond the scale\n(% of the trained mean)")
    for a in ax.ravel():
        a.tick_params(axis="x", labelbottom=True)
    finish(fig, ax, "f9_tuning_scale_shape", "Figure 9 — per E cell that fires: does it keep its digit preference, "
           "how much are all its weights scaled, and what changes beyond that scale (box: 25-75 %, whiskers: 10-90 %)",
           variants=ORDER, ncol=4, xlabel=None)


def accuracy_mechanism_figure(MM):
    """Figure 10: accuracy at 200 s against the rate error and against the tuning kept."""
    fig, ax = panels(2, height=3.6)
    for c, net in enumerate(NETS):
        for r, (xkey, xlabel) in enumerate((("rate_error", "rate error: mean |rate − frozen rate| / mean rate, last 5 s"),
                                            ("tuning", "tuning kept (median over the cells that fire)"))):
            a = ax[r, c]
            for v in ORDER:
                q = MM[net, v]
                x = q[xkey] if xkey == "rate_error" else float(np.median(q["tuning"]))
                a.plot([x], [q["acc"]], "o", ms=10, color=S.color(v), mfc="white" if S.dotted(v) else S.color(v),
                       mew=2.0, zorder=3)
                a.annotate(SHORTER[v], (x, q["acc"]), xytext=(7, -12) if S.dotted(v) else (7, 4),
                           textcoords="offset points", fontsize=7.5, color=S.color(v))  # pairs: one above, one below
            f = MM[net, "frozen"]
            if xkey == "rate_error":
                a.plot([f["rate_error"]], [f["acc"]], "*", ms=14, color=S.COLORS["frozen"], zorder=3)
                a.annotate("frozen", (f["rate_error"], f["acc"]), xytext=(-8, 8), textcoords="offset points", fontsize=7.5,
                           ha="right")
            else:
                a.plot([1.0], [f["acc"]], "*", ms=14, color=S.COLORS["frozen"], zorder=3)
            a.axhline(f["acc"], color=S.COLORS["frozen"], lw=1, ls="--", zorder=0)
            a.set(xlabel=xlabel, ylabel="test accuracy at 200 s (%)")
            a.margins(x=0.08, y=0.1)  # room for the labels at the edges
    fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=9, color=S.COLORS[k], label=S.FAMILY_LABELS[k])
                        for k in ("vr", "vr_ads", "gutig", "calcium")]
               + [Line2D([], [], ls="none", marker="o", ms=9, color="#555555", label="w* / calcium rate set (filled)"),
                  Line2D([], [], ls="none", marker="o", ms=9, color="#555555", mfc="white", mew=2,
                         label="w_info / calcium pair set (open)"),
                  Line2D([], [], ls="none", marker="*", ms=12, color=S.COLORS["frozen"], label="frozen (trained)")],
               loc="outside lower center", ncol=4, fontsize=8.5, frameon=False)
    label_panels(ax)
    fig.suptitle("Figure 10 — accuracy at 200 s against how far the cells' rates moved (top) and how well the cells kept "
                 "their digit preference (bottom)", fontsize=12, fontweight="bold")
    io.save_figure(fig, "f10_accuracy_vs_rates_and_tuning", folder=FIGURES)
    plt.show()


def mechanism_table(MM):
    print(f"{'':24s}" + "".join(f"{io.LABELS[n] + ' ' + k:>15s}" for n in NETS
                                for k in ("tuning", "scale", "shape %", "rate err", "acc %")))
    for v in ORDER:
        row = ""
        for n in NETS:
            q = MM[n, v]
            row += (f"{np.median(q['tuning']):15.3f}{np.median(q['scale']):15.2f}{100 * np.median(q['shape']):15.1f}"
                    f"{q['rate_error']:15.2f}{q['acc']:15.1f}")
        print(f"{S.SHORT[v]:24s}" + row)
    print(f"{'frozen':24s}" + "".join(f"{'':>15s}{'':>15s}{'':>15s}{MM[n, 'frozen']['rate_error']:15.2f}"
                                      f"{MM[n, 'frozen']['acc']:15.1f}" for n in NETS))


# --- Figure 11: the drift of a synapse against its starting weight (two-cell bench) ---------------------------

BENCH_STARTS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # x the rule's target
BENCH = dict(seconds=4.0, synapses=300, seed=3)


def drift_bench(net, *, starts=BENCH_STARTS, rerun=False):
    """Uncorrelated Poisson pre (an MNIST input's mean rate) and post (the network's mean frozen E rate) trains, the
    same for every rule; each STDP variant starts at multiples of its target, calcium at any weight (it is relative).
    Returns {variant: (start weights uS, drift % of the start per s)}; cached in data/5_rule_comparison/findings/."""
    import rules

    pre_hz, post_hz = P.RATE_PROTOCOL["pre_hz"], float(io.load_ads_goals(net).mean())
    key = dict(net=net, starts=list(starts), pre_hz=pre_hz, post_hz=round(post_hz, 6), version="drift-bench/v1",
               **BENCH)
    path = io.DATA / "findings" / f"drift_bench_{net}.npz"
    if not rerun and path.is_file() and path.with_suffix(".json").is_file() \
            and json.loads(path.with_suffix(".json").read_text()) == key:
        with np.load(path) as d:
            return {v: (d[f"{v}__w"], d[f"{v}__drift"]) for v in ORDER if f"{v}__w" in d.files}
    rng = np.random.default_rng(BENCH["seed"])
    steps = int(round(BENCH["seconds"] * 1000 / rules.DT_MS))
    pre = rules.poisson_trains(pre_hz, steps, BENCH["synapses"], rng)
    post = rules.poisson_trains(post_hz, steps, BENCH["synapses"], rng)
    out = {}
    for v in ORDER:
        q = P.variant_params(net, v)
        if q["rule"] == "calcium":
            r = rules.run_calcium(q["calcium"]["params"], pre, post, 1.0)
            d = 100 * (r["w"].mean() - 1.0) / BENCH["seconds"]
            out[v] = (np.array([1e-4, 1.0]), np.array([d, d]))  # relative: the same at every weight
        elif v.startswith("vr_ads"):
            continue  # per pair van Rossum + ADS is van Rossum (ADS needs the network's rates)
        else:
            cfg = P.stdp_config(net, v)
            w_t = q["w_target_us"]
            ws = np.array([m * w_t for m in starts if m * w_t < cfg["w_max"]])
            out[v] = (ws, np.array([100 * (rules.run_stdp(cfg, pre, post, w0)["w"].mean() / w0 - 1) / BENCH["seconds"]
                                    for w0 in ws]))
    arrays = {f"{v}__{k}": x for v, (w, d) in out.items() for k, x in (("w", w), ("drift", d))}
    io.save_npz_json(path, arrays)
    path.with_suffix(".json").write_text(json.dumps(key))
    return out


def drift_figure(R, M):
    fig, ax = panels(1, height=4.4)
    edges = np.logspace(-3, 0, 61)
    for c, net in enumerate(NETS):
        a = ax[0, c]
        b = drift_bench(net)
        with np.load(RUNS / "weights" / f"{net}__{ORDER[0]}.npz") as d:
            w_tr = d["w_0s"][d["w_0s"] > 0]
        h, _ = np.histogram(w_tr, edges)
        tw = a.twinx()
        tw.stairs(100 * h / w_tr.size, edges, color="#e6e6e6", fill=True, lw=0)
        tw.set_ylim(0, 100 * h.max() / w_tr.size * 1.5)
        tw.spines["right"].set_visible(True)
        tw.tick_params(axis="y", colors="#9a9a9a", labelsize=7)
        tw.set_ylabel("trained synapses (% per bin)", color="#9a9a9a", fontsize=8)
        tw.grid(False)
        a.set_zorder(tw.get_zorder() + 1)
        a.patch.set_visible(False)
        for v, (w, d) in b.items():
            if v.startswith("calcium"):
                a.axhline(d[0], **S.kw(v), label=f"{S.SHORT[v]} (any weight)")
            else:
                a.plot(w, d, marker="o", ms=5, mfc="white" if S.dotted(v) else S.color(v), label=S.SHORT[v], **S.kw(v))
        a.axhline(0, color=S.GREY, lw=1)
        a.axvline(M[net]["w_star_us"], color=S.GREY, lw=1.0)
        a.axvline(M[net]["w_info_us"], color=S.GREY, lw=1.2, ls=":")
        a.set_xscale("log")
        a.set(xlim=(1e-3, 1.0), xlabel="weight at the start (µS, log)", ylabel="initial drift (% of the start per s)")
        a.set_title(f"{io.LABELS[net]}: pre {P.RATE_PROTOCOL['pre_hz']:.1f} Hz, post "
                    f"{io.load_ads_goals(net).mean():.1f} Hz (its mean frozen E rate), independent",
                    fontweight="bold", fontsize=10)
        a.legend(loc="upper right", fontsize=8, handlelength=3.2, frameon=True, framealpha=0.9, edgecolor="none")
    label_panels(ax)
    fig.suptitle("Figure 11 — uncorrelated firing: van Rossum pulls every synapse to his target, Gütig barely pulls, "
                 "calcium scales every weight by the same share", fontsize=12, fontweight="bold")
    io.save_figure(fig, "f11_drift_against_weight", folder=FIGURES)
    plt.show()
    print(f"{'drift (% of the start per s)':30s}" + "".join(f"{f'{m:g} w_t':>9s}" for m in BENCH_STARTS))
    for net in NETS:
        b = drift_bench(net)
        for v, (w, d) in b.items():
            if v.startswith("calcium"):
                print(f"{io.LABELS[net] + ' ' + S.SHORT[v]:30s}{d[0]:+9.2f}  (at every weight)")
            else:
                print(f"{io.LABELS[net] + ' ' + S.SHORT[v]:30s}" + "".join(f"{x:+9.2f}" for x in d))
