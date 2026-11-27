"""Figures shared by the notebooks of section 3 (trained networks).

Colour shows the homeostasis, line style the rule, so every figure reads the
same way:
    frozen                      black
    van Rossum (with noise)     red, solid         (no noise: light red, dotted)
    van Rossum, paper speed     light red, solid, thick
    + cell homeostasis          blue (cyan), solid
    + network homeostasis       amber, solid
    additive + network          amber, dash-dot-dot
    Gütig                       red, dashed
    calcium (Graupner-Brunel)   grey, dash-dot
Rasters keep the house style: dots, I above E.
"""

from __future__ import annotations

import numpy as np

import snn_tools

T = snn_tools.theme_module()
STYLE = {
    "frozen": dict(color=T.INK_BLACK, ls="-", lw=1.8),
    "vr": dict(color=T.DEEP_RED, ls="-", lw=1.4),
    "vr_no_noise": dict(color=T.DEEP_RED_LIGHT, ls=":", lw=1.6),
    "vr_cell": dict(color=T.ELECTRIC_CYAN, ls="-", lw=1.4),
    "vr_network": dict(color=T.AMBER, ls="-", lw=1.4),
    "additive_network": dict(color=T.AMBER, ls=(0, (8, 2, 2, 2, 2, 2)), lw=1.6),
    "vr_paper_speed": dict(color=T.DEEP_RED_LIGHT, ls="-", lw=2.4),
    "gutig": dict(color=T.DEEP_RED, ls="--", lw=1.4),
    "calcium": dict(color=T.GREY_MID, ls="-.", lw=1.4),
}


def style(condition):
    return STYLE.get(condition, dict(color=T.GREY_DARK, ls=":", lw=1.2))


def legend(ax, **kw):
    ax.legend(frameon=False, fontsize=kw.pop("fontsize", 7), **kw)


def rates_over_time(ax, rates, presentation_s, pop, labels):
    """Population rate in every presentation window, one line per condition."""
    for cond, r in rates.items():
        t = (np.arange(len(r[pop])) + 0.5) * presentation_s
        ax.plot(t, r[pop], label=labels[cond], **style(cond))
    ax.set(xlabel="time (s)", ylabel=f"{pop} rate (Hz)")


def block_lines(ax, measures, pop, key, ylabel, block_s=1.0, labels=None):
    """One per-block measure over time, one line per condition."""
    for cond, m in measures.items():
        values = m[pop][key]
        t = (np.arange(len(values)) + 0.5) * block_s
        ax.plot(
            t,
            values,
            marker="o",
            ms=3,
            label=None if labels is None else labels[cond],
            **style(cond),
        )
    ax.set(xlabel="time (s)", ylabel=ylabel)


def overlay_raster(
    ax, results, sizes, start_ms, stop_ms, *, colors, labels, e_cells=256, i_cells=None
):
    """Spikes of several runs in the same window, on top of each other.

    The runs saw the same input spikes, so any difference is plasticity's. E
    cells 0..e_cells-1 at the bottom, I cells above (house style). Dots.
    """
    i_cells = sizes.get("I", 0) if i_cells is None else i_cells
    for k, (name, result) in enumerate(results.items()):
        for pop, n_show, offset in (("E", e_cells, 0), ("I", i_cells, e_cells)):
            if f"{pop}_time_ms" not in result or n_show == 0:
                continue
            t = result[f"{pop}_time_ms"]
            c = result[f"{pop}_cell"].astype(np.int64)
            keep = (t >= start_ms) & (t < stop_ms) & (c < n_show)
            ax.plot(
                t[keep] - start_ms,
                c[keep] + offset,
                ".",
                ms=1.6 if k == 0 else 1.2,
                color=colors[name],
                alpha=0.8 if k == 0 else 0.6,
                label=labels[name] if pop == "E" else None,
            )
    if i_cells:
        ax.axhline(e_cells, color=T.GREY_LIGHT, lw=0.8)
        ax.set_yticks([e_cells / 2, e_cells + i_cells / 2], ["E", "I"])
    else:
        ax.set_yticks([e_cells / 2], ["E"])
    ax.set(
        xlim=(0, stop_ms - start_ms), xlabel=f"time from {start_ms / 1000:.1f} s (ms)"
    )


def isi_overlay(ax, measures, pop, edges, which="last", labels=None):
    """ISI distribution of one block (pooled over cells), normalised."""
    centres = np.sqrt(edges[:-1] * edges[1:])
    for cond, m in measures.items():
        h = np.asarray(m["ends"][(pop, which)]["isi"], dtype=float)
        if h.sum() == 0:
            continue
        ax.plot(
            centres,
            h / h.sum(),
            label=None if labels is None else labels[cond],
            **style(cond),
        )
    ax.set(xscale="log", xlabel="ISI (ms)", ylabel="share of intervals")


def spectrum_overlay(ax, measures, pop, which="last", labels=None, band=(0, 250)):
    """Power spectrum of the population rate in one block."""
    for cond, m in measures.items():
        end = m["ends"][(pop, which)]
        f, p = end["frequencies"], end["power"]
        if len(f) == 0:
            continue
        keep = (f >= band[0]) & (f <= band[1])
        ax.plot(
            f[keep],
            p[keep],
            label=None if labels is None else labels[cond],
            **style(cond),
        )
    ax.set(yscale="log", xlabel="frequency (Hz)", ylabel=f"{pop} rate power")


def weight_histograms(ax, results, edges, labels, *, initial_from="vr"):
    """Distribution of the existing weights: trained (grey) and after the stream."""
    centres = np.sqrt(edges[:-1] * edges[1:])
    first = results.get(initial_from) or next(iter(results.values()))
    h0 = first["w_histogram"][0].astype(float)
    ax.fill_between(
        centres,
        h0 / h0.sum(),
        color=T.GREY_LIGHT,
        alpha=0.6,
        step="mid",
        label="trained",
    )
    for cond, r in results.items():
        h = r["w_histogram"][-1].astype(float)
        ax.step(centres, h / h.sum(), where="mid", label=labels[cond], **style(cond))
    ax.set(
        xscale="log",
        xlabel=r"weight ($\mu$S, nonzero only)",
        ylabel="share of synapses",
    )


def relative_change_by_w0(ax, results, labels, *, bins=None, rows=None):
    """Mean relative change dW / W0 of the existing synapses, binned by W0."""
    for cond, r in results.items():
        w0 = r["w_snapshot_000"].astype(np.float64)
        last = r[f"w_snapshot_{int(r['snapshot_at'][-1]):03d}"].astype(np.float64)
        if rows is not None:
            w0, last = w0[rows], last[rows]
        present = w0 > 0
        x, d = w0[present], (last[present] - w0[present]) / w0[present]
        edges = bins if bins is not None else np.quantile(x, np.linspace(0, 1, 21))
        index = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
        mean = np.bincount(index, weights=d, minlength=len(edges) - 1) / np.maximum(
            np.bincount(index, minlength=len(edges) - 1), 1
        )
        centres = np.sqrt(edges[:-1] * edges[1:])
        ax.plot(centres, mean, marker="o", ms=3, label=labels[cond], **style(cond))
    ax.axhline(0, color=T.GREY_LIGHT, lw=0.8)
    ax.set(
        xscale="log",
        xlabel=r"trained weight $W_0$ ($\mu$S)",
        ylabel=r"mean $\Delta W / W_0$",
    )


def accuracy_bars(ax, accuracy, conditions, labels, points):
    """Test accuracy (%) per condition at each evaluation point."""
    width = 0.8 / len(points)
    x = np.arange(len(conditions))
    shades = [T.GREY_LIGHT, T.GREY_MID, T.INK_BLACK, T.DEEP_RED]
    for k, point in enumerate(points):
        values = [accuracy[c].get(point, np.nan) for c in conditions]
        ax.bar(
            x + (k - (len(points) - 1) / 2) * width,
            values,
            width,
            color=shades[k % len(shades)],
            label=point,
        )
    ax.set_xticks(x, [labels[c] for c in conditions], rotation=35, ha="right")
    ax.set(ylabel="test accuracy (%)")


def per_cell_rates(ax, frozen_rates, rates, labels):
    """Each E cell's rate in the last second against its frozen rate."""
    top = max(
        1.0, float(np.nanmax([frozen_rates.max()] + [r.max() for r in rates.values()]))
    )
    for cond, r in rates.items():
        ax.plot(
            frozen_rates,
            r,
            ".",
            ms=2,
            alpha=0.6,
            color=style(cond)["color"],
            label=labels[cond],
        )
    ax.plot([0, top], [0, top], color=T.GREY_LIGHT, lw=1)
    ax.set(
        xlabel="frozen rate (Hz)",
        ylabel="plastic rate (Hz)",
        xscale="symlog",
        yscale="symlog",
    )


def scorecard(rows, columns, *, title=""):
    """Print a fixed-width table of dicts."""
    if title:
        print(title)
    head = f"{'condition':42s}" + "".join(f"{c[0]:>{c[2]}s}" for c in columns)
    print(head)
    print("-" * len(head))
    for name, row in rows.items():
        line = f"{name:42s}"
        for key, _, width, fmt in ((c[1], c[0], c[2], c[3]) for c in columns):
            value = row.get(key, np.nan)
            text = (
                format(value, fmt)
                if isinstance(value, (int, float, np.floating))
                else str(value)
            )
            line += f"{text:>{width}s}"
        print(line)
