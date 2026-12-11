"""Single synapses in the 50-s runs: what each rule did to them, from the saved snapshots.

Part 4 (and 4b, 4d) saved the full X->E matrix every 5 s:
    data/4_rule_comparison/4_long/cache/<stream>/<network>/<condition>.npz   (w_snapshot_000 ... w_snapshot_250)
This module reads those snapshots (nothing is simulated) and measures, for the synapses
that saw spike pairs:
- trajectories of a sample of synapses (the same synapses for every rule);
- the mean change over time of three groups, set by the trained weight w0:
  weak (w0 < 0.5 w*), near w* (0.8-1.25 w*), strong (w0 > 2 w*);
- the mean change against w0 (binned), at 10 s and 50 s;
- how strongly the change follows the trained weight: the slope b of
  dw = a + b w0 (least squares; b = -1 would erase every deviation from the mean,
  b = 0 leaves the pattern alone) and the correlation between dw and w0.

"Saw spike pairs" = the synapse changed in Gütig's run (deterministic, no noise). A
synapse whose input never fired, or whose cell never fired, does not change under
either STDP rule.

Used by final_figures.ipynb (Figure 11) and rule_speed_matching.ipynb. Kept outside
the notebooks, like raster_overlay.py. Only NumPy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "4_rule_comparison"

# final-figure variant -> condition name in the part-4 cache (part 4d's runs without noise included if run)
VARIANT_CONDITION = {
    "vr": "vr",
    "vr_no_noise": "vr_no_noise",
    "vr_ads_slow": "vr_cell_slow",
    "vr_ads_slow_no_noise": "vr_cell_slow_no_noise",
    "gutig": "gutig",
    "calcium": "calcium",
}
GROUPS = {"weak": (0.0, 0.5), "near": (0.8, 1.25), "strong": (2.0, np.inf)}  # w0 / w*
GROUP_LABELS = {"weak": "weak (w0 < 0.5 w*)", "near": "near w* (0.8–1.25 w*)", "strong": "strong (w0 > 2 w*)"}
BIN_EDGES = np.array([1e-3, 0.03, 0.1, 0.25, 0.5, 0.8, 1.25, 2.0, 3.0, 5.0, 10.0])  # w0 / w*


def cache_path(net, condition, stream="ten_digits"):
    return DATA / "4_long" / "cache" / stream / net / f"{condition}.npz"


def available(net, variants=tuple(VARIANT_CONDITION), stream="ten_digits"):
    """The variants whose 50-s run is in the cache."""
    return [v for v in variants if cache_path(net, VARIANT_CONDITION[v], stream).is_file()]


def snapshots(net, variant, stream="ten_digits"):
    """(times in s [k], weights float32 [k, 784, 1024]) of one run."""
    with np.load(cache_path(net, VARIANT_CONDITION[variant], stream)) as d:
        names = sorted(k for k in d.files if k.startswith("w_snapshot_"))
        w = np.stack([d[k] for k in names])
        pres_ms = float(d["presentation_ms"]) if "presentation_ms" in d.files else 200.0
    t = np.array([int(k.rsplit("_", 1)[1]) for k in names]) * pres_ms / 1000.0
    return t, w


def analyse(net, w_star, *, variants=None, n_sample=40, seed=0, stream="ten_digits"):
    """Everything Figure 11 draws for one network. Returns a dict (see the module docstring)."""
    variants = available(net, variants or tuple(VARIANT_CONDITION), stream)
    reference = "gutig" if "gutig" in variants else variants[0]
    t, w = snapshots(net, reference, stream)
    w0 = w[0].ravel().astype(np.float64)
    active = np.flatnonzero((w0 > 0) & (w[-1].ravel() != w[0].ravel()))
    del w
    x = w0[active] / w_star  # trained weight in units of w*
    # the sample: random synapses, stratified by deciles of the trained weight
    rng = np.random.default_rng(seed)
    order = np.argsort(x, kind="stable")
    per = max(1, n_sample // 10)
    sample = np.concatenate([rng.choice(part, per, replace=False) for part in np.array_split(order, 10)])
    sample = sample[np.argsort(x[sample])]
    groups = {g: (x >= lo) & (x < hi) for g, (lo, hi) in GROUPS.items()}
    bins = np.clip(np.digitize(x, BIN_EDGES) - 1, 0, len(BIN_EDGES) - 2)
    out = dict(net=net, w_star=w_star, t_s=t, variants=variants, n_active=active.size,
               n_existing=int((w0 > 0).sum()), sample_w0=x[sample],
               group_share={g: float(m.mean()) for g, m in groups.items()},
               bin_edges=BIN_EDGES, bin_count=np.bincount(bins, minlength=len(BIN_EDGES) - 1),
               tracks={}, group_mean={}, bin_mean={}, slope={}, corr={}, intercept={}, distance={},
               abs_share={})
    i10 = int(np.argmin(np.abs(t - 10)))
    for v in variants:
        tv, wv = snapshots(net, v, stream)
        if len(tv) != len(t):
            raise ValueError(f"{net}/{v}: {len(tv)} snapshots, expected {len(t)}")
        flat = wv.reshape(len(tv), -1)
        dw = (flat[:, active].astype(np.float64) - w0[active][None, :]) / w_star  # [time, synapse], in w*
        del wv, flat
        out["tracks"][v] = x[sample][None, :] + dw[:, sample]
        out["group_mean"][v] = {g: dw[:, m].mean(axis=1) for g, m in groups.items()}
        out["bin_mean"][v] = np.array([[dw[k, bins == b].mean() if np.any(bins == b) else np.nan
                                        for b in range(len(BIN_EDGES) - 1)] for k in (i10, -1)])
        fits = [np.polyfit(x, dw[k], 1) for k in range(len(t))]
        out["slope"][v] = np.array([f[0] for f in fits])
        out["intercept"][v] = np.array([f[1] for f in fits])
        out["corr"][v] = np.array([np.corrcoef(x, dw[k])[0, 1] if k else np.nan for k in range(len(t))])
        out["distance"][v] = np.abs(dw).mean(axis=1) / x.mean()  # mean |dw| / mean w0, active synapses
        total = np.abs(dw[-1]).sum()
        out["abs_share"][v] = {g: float(np.abs(dw[-1, m]).sum() / total) for g, m in groups.items()}
    return out
