"""Figure 6 of rule_comparison.ipynb: each plastic raster drawn over the frozen raster.

The code lives here, not in the notebook, so that an open Jupyter tab cannot save an
old copy of it over a new one. The notebook cell only imports and calls it:

    import importlib, raster_overlay
    importlib.reload(raster_overlay)
    for net in S.NETWORKS:
        raster_overlay.raster_figure(net, r3, STREAM)
    raster_overlay.divergence_table(r3)

What is drawn, per network:
  - one column per plastic rule (S.VARIANTS), two rows: the first 250 ms and the last 250 ms;
  - underneath, in light grey and slightly larger dots: the frozen network's spikes in the same window;
  - on top, in the rule's colour (E) and dark grey (I): the plastic network's spikes.
Where the two networks agree, the coloured dot covers the grey one. Grey dots left showing are
spikes the frozen network fired and the plastic one did not; coloured dots off the grey are new.
Above each panel: the plastic network's E spike count in the window divided by the frozen one's,
and the share of its E spikes that fall within 0.5 ms of a frozen spike of the same cell.

divergence_table prints that share in sub-windows of the first 250 ms (all E cells), so you can
read off when each network stops following the frozen one.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style as S

FROZEN_GREY = "#c9c9c9"  # the frozen network, underneath
I_GREY = "#4d4d4d"  # plastic I cells, on top
GAP = 10  # rows of white space between the E block and the I block


def _spikes(r3, net, variant, pop, window, n_keep):
    """Spike times (s) and cell indices of the first n_keep cells, or (None, None) if not recorded."""
    t = r3(net, variant, f"raster_{pop}_t_{window}")
    c = r3(net, variant, f"raster_{pop}_c_{window}")
    if t is None or c is None:
        return None, None
    keep = c < n_keep
    return t[keep] / 1000.0, c[keep]


def _on_frozen(t, c, t0, c0, tol_s):
    """For each plastic spike: does the same cell have a frozen spike within tol_s?"""
    hit = np.zeros(len(t), dtype=bool)
    for cell in np.unique(c):
        ref = np.sort(t0[c0 == cell])
        mine = c == cell
        if ref.size == 0:
            continue
        x = t[mine]
        i = np.clip(np.searchsorted(ref, x), 1, max(ref.size - 1, 1))
        if ref.size == 1:
            dist = np.abs(ref[0] - x)
        else:
            dist = np.minimum(np.abs(ref[i] - x), np.abs(ref[i - 1] - x))
        hit[mine] = dist <= tol_s
    return hit


def matched_share(t, c, t0, c0, tol_ms=0.5):
    """Share of plastic spikes that fall within tol_ms of a frozen spike of the same cell.
    Times in s (as returned by _spikes). 1.0 = identical activity; near 0 = a different trajectory."""
    if t is None or len(t) == 0:
        return float("nan")
    return float(_on_frozen(t, c, t0, c0, tol_ms / 1000.0).mean())


def divergence_table(r3, nets=None, bins_ms=(0, 10, 25, 50, 100, 250), tol_ms=0.5, variants=None):
    """Print, per network and rule, the share of plastic E spikes on a frozen spike (±tol_ms)
    in sub-windows of the start window, and over the whole end window. All E cells are used.
    variants: the plastic variants to list (default: S.VARIANTS, the notebook's four)."""
    nets = nets or S.NETWORKS
    variants = tuple(variants or S.VARIANTS)
    edges = np.asarray(bins_ms) / 1000.0
    head = " ".join(f"{a}–{b} ms".rjust(10) for a, b in zip(bins_ms[:-1], bins_ms[1:]))
    for net in nets:
        print(f"{S.NET_LABELS[net]}: share of plastic E spikes within ±{tol_ms} ms of a frozen spike")
        print(" " * 18 + head + "   end window")
        t0, c0 = _spikes(r3, net, S.FROZEN, "E", "start", 10**9)
        e0, d0 = _spikes(r3, net, S.FROZEN, "E", "end", 10**9)
        for v in variants:
            t, c = _spikes(r3, net, v, "E", "start", 10**9)
            hit = _on_frozen(t, c, t0, c0, tol_ms / 1000.0)
            parts = []
            for a, b in zip(edges[:-1], edges[1:]):
                m = (t >= a) & (t < b)
                parts.append(f"{100 * hit[m].mean():9.0f}%" if m.any() else " " * 10)
            e, d = _spikes(r3, net, v, "E", "end", 10**9)
            print(f"  {S.SHORT[v]:<16}" + " ".join(parts) + f"   {100 * matched_share(e, d, e0, d0, tol_ms):9.0f}%")
        print()


def raster_figure(net, r3, stream, n_e=200, n_i=64, show=True, variants=None, window_labels=None,
                  name=None, title=None):
    """Plastic-over-frozen rasters for one network. r3(net, variant, key) returns a saved array.

    Defaults draw rule_comparison.ipynb's Figure 6 (part 3, 10 s). final_figures.ipynb passes its
    own variants (with the slow ADS), window labels (the 50-s run), file name and title.
    """
    variants = tuple(variants or S.VARIANTS)
    window_labels = window_labels or {"start": "start (0–0.25 s)", "end": "end (9.75–10 s)"}
    has_i = r3(net, S.FROZEN, "raster_I_t_start") is not None
    fig, axes = plt.subplots(2, len(variants), figsize=(16, 5.6), sharey=True, constrained_layout=True)

    for col, v in enumerate(variants):
        for row, window in enumerate(("start", "end")):
            ax = axes[row, col]

            # 1. the frozen network, underneath
            t0, c0 = _spikes(r3, net, S.FROZEN, "E", window, n_e)
            ax.plot(t0, c0, ".", ms=2.6, color=FROZEN_GREY, rasterized=True, zorder=1)
            if has_i:
                ti0, ci0 = _spikes(r3, net, S.FROZEN, "I", window, n_i)
                ax.plot(ti0, n_e + GAP + ci0, ".", ms=2.6, color=FROZEN_GREY, rasterized=True, zorder=1)

            # 2. the plastic network, on top
            t, c = _spikes(r3, net, v, "E", window, n_e)
            ax.plot(t, c, ".", ms=1.2, color=S.COLORS[v], rasterized=True, zorder=2)
            if has_i:
                ti, ci = _spikes(r3, net, v, "I", window, n_i)
                ax.plot(ti, n_e + GAP + ci, ".", ms=1.2, color=I_GREY, rasterized=True, zorder=2)

            # 3. above the panel: E spikes relative to frozen, and the share that land on a frozen spike
            ratio = len(t) / max(len(t0), 1)
            same = matched_share(t, c, t0, c0)
            ax.text(1.0, 1.01, f"E spikes ×{ratio:.2f} · {100 * same:.0f}% on a frozen spike",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color="#4d4d4d")

            if row == 0:
                ax.set_title(S.LABELS[v], fontsize=9, color="#191919", loc="left", pad=15)
            if col == 0:
                ax.set_ylabel(window_labels[window] + "\ncell")
                ax.set_yticks([n_e / 2] + ([n_e + GAP + n_i / 2] if has_i else []))
                ax.set_yticklabels(["E"] + (["I"] if has_i else []))
            ax.set_xlabel("time (s)")
            ax.grid(False)

    handles = [Line2D([], [], ls="none", marker="o", ms=5, color=FROZEN_GREY, label="frozen network (underneath)")]
    handles += [Line2D([], [], ls="none", marker="o", ms=5, color=S.COLORS[v], label=f"plastic E: {S.SHORT[v]}")
                for v in variants]
    if has_i:
        handles.append(Line2D([], [], ls="none", marker="o", ms=5, color=I_GREY, label="plastic I"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=8, frameon=False)
    fig.suptitle(title or f"{S.NET_LABELS[net]} rasters ({stream}): plastic network over the frozen one", fontsize=11)
    S.save(fig, name or f"3_1_raster_{net}")
    if show:
        plt.show()
    return fig
