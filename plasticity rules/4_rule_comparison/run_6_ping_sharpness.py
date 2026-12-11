"""Part 6 (PING only): how sharp the gamma volleys are, and whether the weights settle, over 10 s.

The question. Part 3 measured rhythmicity in 1-s blocks: how strongly the E rate
oscillates. This part measures something parallel and finer: how *sharp* each gamma
volley is, cycle by cycle, while each rule changes the X->E weights. Next to it, it
measures how much the weights have changed and whether they are settling, so the two
can be compared over the same 10 s.

No new simulation. Part 3's 10-s PING runs (frozen and the four variants) saved every
E and I spike, a weight summary after every 200-ms presentation, and the full X->E
matrices at 0, 2, 5 and 10 s. This script reads those files (the same trajectories as
notebook Figures 6-14) and takes about a minute. If a file is missing, it stops and
names the command that makes it.

Sharpness: a Gaussian fit to every gamma cycle
  1. Cycle clock: the I volleys. In this PING network all 256 I cells fire in the
     same 0.1-ms step, often two or three times, 1-3 ms apart (a burst). I spikes
     closer than 0.5 ms form one volley; volleys closer than 4 ms form one burst. One
     burst marks the end of one cycle.
  2. Each E spike belongs to the cycle whose I burst comes next. E is silent for at
     least 1 ms after every I volley, so the assignment is unambiguous. Its lag is
     its time minus the burst's first I volley (lag <= 0).
  3. Every cycle with at least --min-spikes E spikes: histogram of the lags in
     --bin-ms bins (default 0.1 ms, the simulation step; spike times lie on that
     grid, so finer bins cannot help), least-squares fit of a*exp(-(lag-mu)^2/2s^2)
     from three starting widths, the best fit kept. The I volley cuts the E volley
     at its peak, so this is a Gaussian truncated by inhibition: sigma is the spread
     of the E cells' threshold crossings before inhibition stops them. Small sigma =
     sharp volley. Many cycles also hold a few "precursor" E spikes several ms before
     the volley (a small group that did not trigger I); least squares follows the
     main volley and widens only when the precursors are many. The median sigma
     changes by less than 10 % for bins from 0.1 to 0.5 ms (Figure 6.1d). A quantile
     width, (q75 - q25) / 1.349, is saved as a check.
  4. Summaries: median sigma over the cycles of every presentation (200 ms) and every
     1-s block. The stimulus matters: in the frozen network sigma varies about 2x
     between presentations. So every rule is compared with the frozen run on the
     same presentation: delta sigma = sigma_rule - sigma_frozen, with a 95 %
     bootstrap interval per block (cycles resampled).

Weight change, from the saved summaries (every 200 ms; existing synapses; relative to
the trained mean weight):
  distance      mean |w - w0| / mean w0           how far the weights have moved
  net drift     mean (w - w0) / mean w0           up or down on average
  dissimilarity 1 - corr(w, w0)                   how much the pattern has changed
  drive spread  SD over E cells of (sum_in w / sum_in w0 - 1)
                                                  how unevenly the cells' total
                                                  input changed; an uneven drive
                                                  spreads threshold crossings, so
                                                  this is the weight measure most
                                                  directly tied to volley width
  speed         distance gained per second (1-s differences)
  convergence   from the full matrices: d1 = w(5 s) - w(0), d2 = w(10 s) - w(5 s)
                ratio  = mean |d2| / mean |d1|
                cosine = d1 . d2 / (|d1| |d2|)
                ratio < 1, cosine > 0   slowing down in the same direction: converging
                ratio ~ 1, cosine ~ 1   steady drift: not converging
                cosine ~ 0              random-walk changes (noise)
                cosine < 0              later changes undo earlier ones (pulled back)

Sharpness against weights: delta sigma per presentation against the weight measures
in the middle of that presentation (Spearman rho). Both change with time, so the
script also reports each rule's rho with time: a weight correlation no larger than
the time correlation says nothing beyond "both drift".

From the repository root:

    uv run python "plasticity rules/4_rule_comparison/run_6_ping_sharpness.py"
    uv run python "plasticity rules/4_rule_comparison/run_6_ping_sharpness.py" --plots-only

Options: --stream ten_digits (default) | one_digit; --cache section3 (default, part 3's
folder) | here; --bin-ms 0.1; --min-spikes 20; --plots-only (figures from the saved
file, no fitting).

Output: data/4_rule_comparison/6_sharpness/<stream>.npz / .json and four figures in
4_rule_comparison/results/: 6_1_fit_check, 6_2_sharpness_over_time,
6_3_weight_change_over_time, 6_4_sharpness_vs_weights.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent
sys.path.insert(0, str(HERE))

OUT = FOLDER / "data" / "4_rule_comparison" / "6_sharpness"
SECTION3 = {"one_digit": "02_one_digit", "ten_digits": "03_ten_digits"}
NETWORK = "ping"
N_E = 1024
# notebook name -> part 3 condition (file name)
VARIANTS = {"frozen": "frozen", "vr": "vr", "vr_ads": "vr_cell", "gutig": "gutig", "calcium": "calcium"}
PLASTIC = ("vr", "vr_ads", "gutig", "calcium")

VOLLEY_GAP_MS = 0.5  # I spikes closer than this: one volley
BURST_GAP_MS = 4.0  # I volleys closer than this: one burst = one cycle marker
FIT_STARTS = (0.2, 0.5, 1.0)  # starting widths (ms) of the Gaussian fit
CHECK_BINS_MS = (0.1, 0.2, 0.3, 0.5)  # bin-width check (frozen run)
BLOCK_PRESENTATIONS = 5  # 5 x 200 ms = 1-s blocks
BOOTSTRAPS = 2000
SEED = 6000
EXAMPLE_MS = (100.0, 160.0)  # the stretch of the frozen run drawn in Figure 6.1a
SNAPSHOTS = (0, 25, 50)  # presentations: 0, 5 and 10 s


def cache_dir(stream, where):
    if where == "section3":
        return FOLDER / "data" / "3_trained_networks" / SECTION3[stream]
    return FOLDER / "data" / "4_rule_comparison" / "3_networks" / "cache" / stream


# ---------------------------------------------------------------------------
# Loading part 3's runs
# ---------------------------------------------------------------------------

SPIKE_KEYS = ("E_time_ms", "I_time_ms", "input_sha", "presentation_ms")
WEIGHT_KEYS = ("w_rel_abs_change", "w_rel_net_change", "w_correlation", "w_afferent_sum",
               *(f"w_snapshot_{b:03d}" for b in SNAPSHOTS))


def load_runs(stream, where):
    """The frozen and four plastic PING runs of part 3 (only the arrays this part needs)."""
    folder = cache_dir(stream, where) / NETWORK
    missing = [c for c in VARIANTS.values() if not (folder / f"{c}.npz").is_file()]
    if missing:
        sys.exit(
            f"Missing part 3 runs in {folder}: {', '.join(m + '.npz' for m in missing)}\n"
            "Make them first (simulates only what is missing, PING and COBA):\n"
            f'    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_3_networks.py" --stream {stream}'
        )
    runs = {}
    for v, c in VARIANTS.items():
        path = folder / f"{c}.npz"
        with np.load(path, allow_pickle=False) as d:
            keys = SPIKE_KEYS + (WEIGHT_KEYS if v != "frozen" else ())
            lost = [k for k in keys if k not in d.files]
            if lost:
                sys.exit(f"{path} lacks {lost}: it was saved by an older version; rerun part 3 with --rerun.")
            runs[v] = {k: d[k] for k in keys}
        saved = path.with_suffix(".json")
        when = json.loads(saved.read_text()).get("saved", "?") if saved.is_file() else "?"
        print(f"  {v:8s} <- {path.name:12s} (saved {when}): "
              f"{len(runs[v]['E_time_ms']):,} E and {len(runs[v]['I_time_ms']):,} I spikes", flush=True)
    for v in PLASTIC:
        if not np.array_equal(runs[v]["input_sha"], runs["frozen"]["input_sha"]):
            sys.exit(f"{v}: input spikes differ from the frozen run; the comparison would not be fair.")
    return runs


# ---------------------------------------------------------------------------
# Sharpness: cycles and Gaussian fits
# ---------------------------------------------------------------------------


def gauss(x, a, mu, s):
    return a * np.exp(-0.5 * ((x - mu) / s) ** 2)


def i_bursts(t_i):
    """First and last spike time (ms) of every I burst: the cycle markers."""
    t = np.sort(np.asarray(t_i, dtype=np.float64))
    gap = np.diff(t)
    v0 = np.r_[0, np.nonzero(gap > VOLLEY_GAP_MS)[0] + 1]  # volley starts
    v1 = np.r_[v0[1:], len(t)]
    first, last = t[v0], t[v1 - 1]
    b0 = np.r_[0, np.nonzero(first[1:] - last[:-1] > BURST_GAP_MS)[0] + 1]  # burst starts (in volleys)
    b1 = np.r_[b0[1:], len(first)]
    return first[b0], last[b1 - 1]


def cycles(t_e, t_i):
    """Every cycle: its marker (first I volley of the burst, ms), its length, and the
    lags (ms, <= 0) of the E spikes that precede it since the previous burst."""
    start, end = i_bursts(t_i)
    t = np.sort(np.asarray(t_e, dtype=np.float64))
    out = []
    for k in range(len(start)):
        lo = end[k - 1] if k else -np.inf
        i0 = np.searchsorted(t, lo, side="right")
        i1 = np.searchsorted(t, start[k] + 1e-6, side="right")
        out.append((start[k], start[k] - (end[k - 1] if k else 0.0), t[i0:i1] - start[k]))
    return out


def lag_histogram(lag, bin_ms):
    """Counts in bins centred on the simulation grid, from 1 ms before the earliest
    spike (at least 3 ms) up to the I volley."""
    lo = min(lag.min() - 1.0, -3.0)
    edges = np.arange(np.floor(lo / bin_ms) * bin_ms - bin_ms / 2, bin_ms / 2 + 1e-9, bin_ms)
    h, _ = np.histogram(lag, edges)
    return 0.5 * (edges[1:] + edges[:-1]), h


def fit_cycle(lag, bin_ms):
    """Least-squares Gaussian on one cycle's lag histogram. Returns a, mu, sigma, R^2."""
    from scipy.optimize import curve_fit

    x, h = lag_histogram(lag, bin_ms)
    best = None
    for s0 in FIT_STARTS:
        try:
            p, _ = curve_fit(gauss, x, h, p0=(h.max(), x[np.argmax(h)], s0),
                             bounds=([0.0, x[0], 0.03], [np.inf, 0.3, 10.0]), maxfev=5000)
        except RuntimeError:
            continue
        sse = float(np.sum((h - gauss(x, *p)) ** 2))
        if best is None or sse < best[0]:
            best = (sse, p)
    if best is None:
        return np.nan, np.nan, np.nan, np.nan
    sse, (a, mu, s) = best
    total = float(np.sum((h - h.mean()) ** 2))
    return a, mu, s, (1 - sse / total) if total > 0 else np.nan


def sharpness(run, bin_ms, min_spikes):
    """Per-cycle arrays for one run."""
    rows = []
    for t, length, lag in cycles(run["E_time_ms"], run["I_time_ms"]):
        n = len(lag)
        if n >= min_spikes:
            a, mu, s, r2 = fit_cycle(lag, bin_ms)
            q25, q75 = np.quantile(lag, [0.25, 0.75])
            s_iqr = (q75 - q25) / 1.349
        else:
            a = mu = s = r2 = s_iqr = np.nan
        rows.append((t, length, n, a, mu, s, r2, s_iqr))
    r = np.array(rows, dtype=np.float64)
    names = ("t_ms", "length_ms", "n_e", "amp", "mu_ms", "sigma_ms", "r2", "sigma_iqr_ms")
    return {f"cycle_{k}": r[:, i] for i, k in enumerate(names)}


def per_window(t_ms, values, window_ms, n_windows, stat=np.nanmedian):
    idx = np.floor(t_ms / window_ms).astype(int)
    out = np.full(n_windows, np.nan)
    for k in range(n_windows):
        sel = values[(idx == k) & ~np.isnan(values)]
        if sel.size:
            out[k] = stat(sel)
    return out


def bootstrap_delta(a, f, rng):
    """95 % interval of median(a) - median(f), cycles resampled independently."""
    a, f = a[~np.isnan(a)], f[~np.isnan(f)]
    if a.size < 5 or f.size < 5:
        return np.nan, np.nan
    da = np.median(rng.choice(a, (BOOTSTRAPS, a.size)), axis=1)
    df = np.median(rng.choice(f, (BOOTSTRAPS, f.size)), axis=1)
    return tuple(np.percentile(da - df, [2.5, 97.5]))


# ---------------------------------------------------------------------------
# Weight change
# ---------------------------------------------------------------------------


def weight_change(run, presentation_s):
    """Weight measures at every presentation boundary, speed and the convergence test."""
    n = len(run["w_rel_abs_change"])
    t = np.arange(n) * presentation_s
    distance = 100 * run["w_rel_abs_change"]
    aff = run["w_afferent_sum"]
    has_input = aff[0] > 0
    spread = 100 * (aff[:, has_input] / aff[0, has_input] - 1).std(axis=1)
    step = BLOCK_PRESENTATIONS  # 1 s
    w = {b: run[f"w_snapshot_{b:03d}"].astype(np.float64) for b in SNAPSHOTS}
    present = w[0] > 0
    d1 = (w[SNAPSHOTS[1]] - w[0])[present]
    d2 = (w[SNAPSHOTS[2]] - w[SNAPSHOTS[1]])[present]
    norm = np.linalg.norm(d1) * np.linalg.norm(d2)
    return dict(
        w_t_s=t,
        w_distance_pct=distance,
        w_drift_pct=100 * run["w_rel_net_change"],
        w_dissimilarity=1 - run["w_correlation"],
        w_drive_spread_pct=spread,
        w_speed_t_s=t[step:] - step * presentation_s / 2,
        w_speed_pct_per_s=(distance[step:] - distance[:-step]) / (step * presentation_s),
        w_conv_ratio=np.array(np.abs(d2).mean() / max(np.abs(d1).mean(), 1e-30)),
        w_conv_cosine=np.array(float(d1 @ d2 / norm) if norm > 0 else np.nan),
        w_conv_first_pct=np.array(100 * np.abs(d1).mean() / w[0][present].mean()),
        w_conv_second_pct=np.array(100 * np.abs(d2).mean() / w[0][present].mean()),
    )


def spearman(x, y):
    from scipy.stats import spearmanr

    ok = ~(np.isnan(x) | np.isnan(y))
    return float(spearmanr(x[ok], y[ok])[0]) if ok.sum() > 3 else np.nan


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------


def analyse(stream, where, bin_ms, min_spikes):
    print(f"Loading part 3's PING runs ({stream}):", flush=True)
    runs = load_runs(stream, where)
    presentation_ms = float(runs["frozen"]["presentation_ms"])
    n_pres = len(runs["frozen"]["input_sha"])
    n_blocks = n_pres // BLOCK_PRESENTATIONS
    block_ms = presentation_ms * BLOCK_PRESENTATIONS
    rng = np.random.default_rng(SEED)
    arrays = dict(
        pres_t_s=(np.arange(n_pres) + 0.5) * presentation_ms / 1000,
        block_t_s=(np.arange(n_blocks) + 0.5) * block_ms / 1000,
        check_bins_ms=np.array(CHECK_BINS_MS),
    )
    print(f"\nFitting a Gaussian to every gamma cycle ({bin_ms} ms bins, >= {min_spikes} E spikes):", flush=True)
    for v in VARIANTS:
        tick = time.perf_counter()
        c = sharpness(runs[v], bin_ms, min_spikes)
        t, s = c["cycle_t_ms"], c["cycle_sigma_ms"]
        fitted = ~np.isnan(s)
        arrays.update({f"{v}__{k}": val for k, val in c.items()})
        for name, values in (("sigma_ms", s), ("sigma_iqr_ms", c["cycle_sigma_iqr_ms"]), ("r2", c["cycle_r2"])):
            arrays[f"{v}__pres_{name}"] = per_window(t, values, presentation_ms, n_pres)
            arrays[f"{v}__block_{name}"] = per_window(t, values, block_ms, n_blocks)
        ones = np.ones_like(t)
        arrays[f"{v}__block_cycles_per_s"] = per_window(t, ones, block_ms, n_blocks, np.sum) / (block_ms / 1000)
        arrays[f"{v}__block_participation_pct"] = 100 * per_window(t, c["cycle_n_e"], block_ms, n_blocks) / N_E
        print(f"  {v:8s} {len(t)} cycles, {fitted.sum()} fitted, median sigma {np.nanmedian(s):.3f} ms, "
              f"median R^2 {np.nanmedian(c['cycle_r2']):.2f} ({time.perf_counter() - tick:4.1f} s)", flush=True)

    # each rule against the frozen run, block by block (bootstrap) and presentation by presentation
    tf, sf = arrays["frozen__cycle_t_ms"], arrays["frozen__cycle_sigma_ms"]
    bf = np.floor(tf / block_ms).astype(int)
    for v in PLASTIC:
        t, s = arrays[f"{v}__cycle_t_ms"], arrays[f"{v}__cycle_sigma_ms"]
        b = np.floor(t / block_ms).astype(int)
        arrays[f"{v}__block_dsigma_ms"] = arrays[f"{v}__block_sigma_ms"] - arrays["frozen__block_sigma_ms"]
        ci = np.array([bootstrap_delta(s[b == k], sf[bf == k], rng) for k in range(n_blocks)])
        arrays[f"{v}__block_dsigma_lo_ms"], arrays[f"{v}__block_dsigma_hi_ms"] = ci[:, 0], ci[:, 1]
        arrays[f"{v}__pres_dsigma_ms"] = arrays[f"{v}__pres_sigma_ms"] - arrays["frozen__pres_sigma_ms"]

    # bin-width check on the frozen run
    print("\nBin-width check (frozen run):", flush=True)
    frozen_cycles = [(t, n, lag) for t, n, lag in cycles(runs["frozen"]["E_time_ms"], runs["frozen"]["I_time_ms"])
                     if len(lag) >= min_spikes]
    check = []
    for bw in CHECK_BINS_MS:
        check.append(np.nanmedian([fit_cycle(lag, bw)[2] for _, _, lag in frozen_cycles]))
        print(f"  {bw:.1f} ms bins: median sigma {check[-1]:.3f} ms", flush=True)
    arrays["frozen__check_sigma_ms"] = np.array(check)
    arrays["frozen__lag_ms"] = np.concatenate([lag for _, _, lag in frozen_cycles]).astype(np.float32)
    t_e = np.asarray(runs["frozen"]["E_time_ms"], dtype=np.float64)
    t_i = np.asarray(runs["frozen"]["I_time_ms"], dtype=np.float64)
    arrays["frozen__example_E_ms"] = t_e[(t_e >= EXAMPLE_MS[0]) & (t_e < EXAMPLE_MS[1])].astype(np.float32)
    arrays["frozen__example_I_ms"] = t_i[(t_i >= EXAMPLE_MS[0]) & (t_i < EXAMPLE_MS[1])].astype(np.float32)

    # weights
    print("\nWeight change:", flush=True)
    for v in PLASTIC:
        w = weight_change(runs[v], presentation_ms / 1000)
        arrays.update({f"{v}__{k}": val for k, val in w.items()})
        print(f"  {v:8s} distance from trained at 10 s {w['w_distance_pct'][-1]:5.1f} %, "
              f"0-5 s {float(w['w_conv_first_pct']):5.1f} % vs 5-10 s {float(w['w_conv_second_pct']):5.1f} % "
              f"(ratio {float(w['w_conv_ratio']):.2f}, cosine {float(w['w_conv_cosine']):+.2f})", flush=True)
        # sharpness against weights, presentation by presentation (weights in the middle of it)
        mid = lambda m: 0.5 * (m[:-1] + m[1:])  # noqa: E731
        ds = arrays[f"{v}__pres_dsigma_ms"]
        arrays[f"{v}__pres_distance_pct"] = mid(w["w_distance_pct"])
        arrays[f"{v}__pres_drive_spread_pct"] = mid(w["w_drive_spread_pct"])
        arrays[f"{v}__rho_distance"] = np.array(spearman(ds, arrays[f"{v}__pres_distance_pct"]))
        arrays[f"{v}__rho_spread"] = np.array(spearman(ds, arrays[f"{v}__pres_drive_spread_pct"]))
        arrays[f"{v}__rho_time"] = np.array(spearman(ds, arrays["pres_t_s"]))

    meta = dict(stream=stream, cache=str(cache_dir(stream, where)), network=NETWORK, bin_ms=bin_ms,
                min_spikes=min_spikes, volley_gap_ms=VOLLEY_GAP_MS, burst_gap_ms=BURST_GAP_MS,
                fit_starts_ms=FIT_STARTS, bootstraps=BOOTSTRAPS, seed=SEED,
                presentation_ms=presentation_ms, presentations=n_pres,
                saved=time.strftime("%Y-%m-%d %H:%M:%S"), summary=summary_rows(arrays))
    return arrays, meta


def summary_rows(a):
    rows = {}
    for v in VARIANTS:
        r = dict(sigma_first_s_ms=float(a[f"{v}__block_sigma_ms"][0]),
                 sigma_last_s_ms=float(a[f"{v}__block_sigma_ms"][-1]),
                 cycles_per_s_last=float(a[f"{v}__block_cycles_per_s"][-1]),
                 participation_last_pct=float(a[f"{v}__block_participation_pct"][-1]))
        if v != "frozen":
            r.update(dsigma_last_s_ms=float(a[f"{v}__block_dsigma_ms"][-1]),
                     dsigma_last_s_ci_ms=[float(a[f"{v}__block_dsigma_lo_ms"][-1]),
                                          float(a[f"{v}__block_dsigma_hi_ms"][-1])],
                     dsigma_mean_ms=float(np.nanmean(a[f"{v}__pres_dsigma_ms"])),
                     distance_10s_pct=float(a[f"{v}__w_distance_pct"][-1]),
                     drift_10s_pct=float(a[f"{v}__w_drift_pct"][-1]),
                     drive_spread_10s_pct=float(a[f"{v}__w_drive_spread_pct"][-1]),
                     conv_ratio=float(a[f"{v}__w_conv_ratio"]), conv_cosine=float(a[f"{v}__w_conv_cosine"]),
                     rho_distance=float(a[f"{v}__rho_distance"]), rho_spread=float(a[f"{v}__rho_spread"]),
                     rho_time=float(a[f"{v}__rho_time"]))
        rows[v] = r
    return rows


def print_summary(meta):
    import style as S

    rows = meta["summary"]
    print("\nSummary (PING, 10 s). sigma = median Gaussian width of the E volley; smaller = sharper.")
    print(f"{'':14s} {'sigma 0-1 s':>11s} {'sigma 9-10 s':>12s} {'d-sigma 9-10 s [95% CI]':>27s} "
          f"{'cycles/s':>8s} {'dist 10 s':>9s} {'ratio':>6s} {'cosine':>7s} {'rho dist':>8s} {'rho time':>8s}")
    for v, r in rows.items():
        line = f"{S.SHORT[v]:14s} {r['sigma_first_s_ms']:9.3f} ms {r['sigma_last_s_ms']:10.3f} ms "
        if v == "frozen":
            line += f"{'(reference)':>27s} {r['cycles_per_s_last']:8.1f}"
        else:
            lo, hi = r["dsigma_last_s_ci_ms"]
            line += (f"{r['dsigma_last_s_ms']:+10.3f} [{lo:+.3f}, {hi:+.3f}] ms {r['cycles_per_s_last']:8.1f} "
                     f"{r['distance_10s_pct']:7.1f} % {r['conv_ratio']:6.2f} {r['conv_cosine']:+7.2f} "
                     f"{r['rho_distance']:+8.2f} {r['rho_time']:+8.2f}")
        print(line)
    print("\nHow to read it:")
    print("  d-sigma < 0: sharper volleys than the frozen network on the same presentations; > 0: wider.")
    print("  A d-sigma interval that contains 0: no difference this run can resolve.")
    print("  dist: mean |w - w0| as % of the trained mean weight.")
    print("  ratio < 1 with cosine > 0: weights slowing down along one direction (converging);")
    print("  ratio ~ 1 with cosine ~ 1: steady drift; cosine ~ 0: noise-like; cosine < 0: pulled back.")
    print("  rho dist vs rho time: if they are about equal, sharpness and weights only share a time trend.")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def make_figures(a, meta):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    import style as S

    S.apply_theme()
    names = ("frozen", *PLASTIC)
    stream = meta["stream"]
    tb, tp = a["block_t_s"], a["pres_t_s"]
    legend_all = [Line2D([], [], color=S.COLORS[v], lw=2, marker="o", ms=4, label=S.LABELS[v]) for v in names]
    legend_rules = legend_all[1:]
    paths = []

    # --- 6.1: does the Gaussian describe a gamma volley? ------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    bw = meta["bin_ms"]
    e, i = a["frozen__example_E_ms"].astype(float), a["frozen__example_I_ms"].astype(float)
    edges = np.arange(EXAMPLE_MS[0] - bw / 2, EXAMPLE_MS[1] + bw, bw)
    h, _ = np.histogram(e, edges)
    centres = 0.5 * (edges[1:] + edges[:-1])
    ax[0, 0].bar(centres, h, width=bw, color="#9c9c9c", label=f"E spikes per {bw} ms")
    start, _ = i_bursts(i) if len(i) else (np.array([]), None)
    for k, t0 in enumerate(start):
        ax[0, 0].axvline(t0, color="#4d4d4d", lw=1, ls="--", label="I burst (cycle end)" if k == 0 else None)
    tc = a["frozen__cycle_t_ms"]
    sel = (tc >= EXAMPLE_MS[0]) & (tc < EXAMPLE_MS[1]) & ~np.isnan(a["frozen__cycle_sigma_ms"])
    for k, j in enumerate(np.nonzero(sel)[0]):
        x = np.linspace(-4, 0, 200)
        ax[0, 0].plot(tc[j] + x, gauss(x, a["frozen__cycle_amp"][j], a["frozen__cycle_mu_ms"][j],
                                       a["frozen__cycle_sigma_ms"][j]),
                      color="#191919", lw=1.6, label="Gaussian fit" if k == 0 else None)
        ax[0, 0].text(tc[j] - 0.3, a["frozen__cycle_amp"][j] * 1.04, f"σ={a['frozen__cycle_sigma_ms'][j]:.2f}",
                      ha="right", va="bottom", fontsize=7, color="#191919")
    ax[0, 0].set(xlabel="time (ms)", ylabel="E spikes per bin",
                 title=f"Frozen PING, {EXAMPLE_MS[0]:.0f}–{EXAMPLE_MS[1]:.0f} ms: one fit per cycle")
    ax[0, 0].legend(loc="upper right", fontsize=7.5)

    lag = a["frozen__lag_ms"].astype(float)
    x, hl = lag_histogram(lag, bw)
    keep = x >= -3
    ax[0, 1].bar(x[keep], hl[keep] / hl.max(), width=bw, color="#9c9c9c", label="all frozen cycles, pooled")
    mu, sg = np.nanmedian(a["frozen__cycle_mu_ms"]), np.nanmedian(a["frozen__cycle_sigma_ms"])
    xx = np.linspace(-3, 0, 300)
    ax[0, 1].plot(xx, gauss(xx, 1, mu, sg), color="#191919", lw=1.8,
                  label=f"Gaussian, median fit: μ={mu:.2f}, σ={sg:.2f} ms")
    ax[0, 1].axvline(0, color="#4d4d4d", lw=1, ls="--", label="I volley (lag 0)")
    ax[0, 1].set(xlabel="E spike time relative to the cycle's I volley (ms)", ylabel="share of the peak",
                 title="The E volley is cut at its peak by the I volley")
    ax[0, 1].legend(loc="upper left", fontsize=7.5)

    bins = np.linspace(0, 1.6, 65)
    for v in names:
        s = a[f"{v}__cycle_sigma_ms"]
        ax[1, 0].hist(s[~np.isnan(s)], bins, histtype="step", lw=1.6, color=S.COLORS[v],
                      label=f"{S.SHORT[v]}: median {np.nanmedian(s):.3f} ms")
    ax[1, 0].set(xlabel="σ of one cycle (ms)", ylabel="cycles", title="Width of every cycle, whole 10 s")
    ax[1, 0].legend(fontsize=7.5)

    ax[1, 1].plot(a["check_bins_ms"], a["frozen__check_sigma_ms"], "o-", color="#191919", lw=2, ms=6,
                  label="Gaussian fit (median over cycles)")
    ax[1, 1].axhline(np.nanmedian(a["frozen__cycle_sigma_iqr_ms"]), color="#9c9c9c", lw=1.5, ls="--",
                     label="quantile width (q75 − q25)/1.349")
    ax[1, 1].axvline(bw, color="#4d4d4d", lw=1, ls=":", label=f"bin used ({bw} ms)")
    ax[1, 1].set(xlabel="bin width (ms)", ylabel="median σ (ms)", title="Frozen run: σ against bin width",
                 ylim=(0, 1.2 * np.nanmax(a["frozen__check_sigma_ms"])))
    ax[1, 1].legend(fontsize=7.5, loc="lower right")
    S.label_panels(ax)
    fig.suptitle(f"6.1  PING ({stream}): a Gaussian per gamma cycle — fit check", fontsize=11)
    paths.append(S.save(fig, "6_1_fit_check"))
    plt.close(fig)

    # --- 6.2: sharpness over time --------------------------------------------------------------
    # row 1: the width itself; row 2: each rule against the frozen run (one panel per rule, so the
    # 95 % bands do not overlap); row 3: cycle rate and participation, the two things that set it.
    fig = plt.figure(figsize=(15, 10.5), constrained_layout=True)
    grid = fig.add_gridspec(3, 4)
    top = fig.add_subplot(grid[0, :])
    deltas = [fig.add_subplot(grid[1, 0])]
    deltas += [fig.add_subplot(grid[1, k], sharey=deltas[0]) for k in range(1, 4)]
    rate, part = fig.add_subplot(grid[2, :2]), fig.add_subplot(grid[2, 2:])
    top.plot(tp, a["frozen__pres_sigma_ms"], color=S.COLORS["frozen"], lw=0.8, alpha=0.3,
             label="frozen, per 200-ms presentation (the stimulus alone moves σ this much)")
    for v in names:
        style = dict(color=S.COLORS[v], lw=2, marker="o", ms=4)
        top.plot(tb, a[f"{v}__block_sigma_ms"], **style)
        rate.plot(tb, a[f"{v}__block_cycles_per_s"], **style)
        part.plot(tb, a[f"{v}__block_participation_pct"], **style)
    top.legend(loc="upper right", fontsize=7.5)
    top.set(ylabel="σ of the E volley (ms)", title="Volley width: median over the cycles of every 1-s block")
    for x, v in zip(deltas, PLASTIC):
        x.fill_between(tb, a[f"{v}__block_dsigma_lo_ms"], a[f"{v}__block_dsigma_hi_ms"],
                       color=S.COLORS[v], alpha=0.18, lw=0, label="95 % bootstrap interval")
        x.plot(tb, a[f"{v}__block_dsigma_ms"], color=S.COLORS[v], lw=2, marker="o", ms=4)
        x.plot(tp, a[f"{v}__pres_dsigma_ms"], color=S.COLORS[v], lw=0.8, alpha=0.35)
        x.axhline(0, color=S.COLORS["frozen"], lw=1.2)
        x.set(title=f"{S.SHORT[v]}: σ − σ frozen", xlabel="plasticity time (s)")
    deltas[0].set_ylabel("σ − σ frozen (ms)\n< 0 sharper, > 0 wider")
    deltas[0].legend(loc="lower left", fontsize=7.5)
    for x in deltas[1:]:
        x.tick_params(labelleft=False)
    rate.set(ylabel="gamma cycles per s", xlabel="plasticity time (s)", title="Cycle rate (gamma frequency)")
    part.set(ylabel="E cells firing per cycle (%)", xlabel="plasticity time (s)",
             title="Participation: median E spikes per cycle / 1024")
    for x in (top, *deltas, rate, part):
        x.set_xlim(0, 10)
    S.label_panels([top, *deltas, rate, part])
    fig.legend(handles=legend_all, loc="outside lower center", ncol=5, fontsize=8)
    fig.suptitle(f"6.2  PING ({stream}): sharpness of the gamma volleys over 10 s of plasticity", fontsize=11)
    paths.append(S.save(fig, "6_2_sharpness_over_time"))
    plt.close(fig)

    # --- 6.3: weight change over time ----------------------------------------------------------
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.2), constrained_layout=True)
    panels = (("w_distance_pct", "mean |w − w0| (% of trained mean)", "Distance from the trained weights"),
              ("w_drift_pct", "mean (w − w0) (% of trained mean)", "Net drift"),
              ("w_dissimilarity", "1 − corr(w, w0)", "Change of the weight pattern"),
              ("w_drive_spread_pct", "SD over E cells (%)", "Spread of the cells' total input change"))
    for k, (key, ylabel, title) in enumerate(panels):
        x = ax.ravel()[k]
        for v in PLASTIC:
            x.plot(a[f"{v}__w_t_s"], a[f"{v}__{key}"], color=S.COLORS[v], lw=2)
        x.axhline(0, color=S.COLORS["frozen"], lw=1.2)
        x.set(xlabel="plasticity time (s)", ylabel=ylabel, title=title, xlim=(0, 10))
    x = ax[1, 1]
    for v in PLASTIC:
        x.plot(a[f"{v}__w_speed_t_s"], a[f"{v}__w_speed_pct_per_s"], color=S.COLORS[v], lw=2)
    x.axhline(0, color=S.COLORS["frozen"], lw=1.2)
    x.set(xlabel="plasticity time (s)", ylabel="distance gained per s (% / s)",
          title="Speed: falls to 0 if the weights settle", xlim=(0, 10))
    x = ax[1, 2]
    x.axhline(1, color="#9c9c9c", lw=1, ls="--")
    x.axvline(0, color="#9c9c9c", lw=1, ls="--")
    for v in PLASTIC:
        cx, cy = float(a[f"{v}__w_conv_cosine"]), float(a[f"{v}__w_conv_ratio"])
        x.plot(cx, cy, "o", ms=10, color=S.COLORS[v], mec="white", mew=1.5)
        x.annotate(S.SHORT[v], (cx, cy), xytext=(8, -3 if v != "vr_ads" else 6), textcoords="offset points",
                   fontsize=7.5, color="#191919")
    for txt, xy in (("converging", (0.55, 0.25)), ("steady drift", (0.75, 1.05)),
                    ("noise-like", (-0.12, 1.25)), ("pulled back", (-0.85, 0.55))):
        x.text(*xy, txt, fontsize=8, color="#4d4d4d", style="italic")
    x.set(xlim=(-1, 1.05), ylim=(0, max(1.6, 1.1 * max(float(a[f'{v}__w_conv_ratio']) for v in PLASTIC))),
          xlabel="cosine(change 0–5 s, change 5–10 s)", ylabel="|change 5–10 s| / |change 0–5 s|",
          title="Convergence test (full matrices at 0, 5, 10 s)")
    S.label_panels(ax)
    fig.legend(handles=[Line2D([], [], color=S.COLORS[v], lw=2, label=S.LABELS[v]) for v in PLASTIC],
               loc="outside lower center", ncol=4, fontsize=8)
    fig.suptitle(f"6.3  PING ({stream}): how the X→E weights change over 10 s (existing synapses)", fontsize=11)
    paths.append(S.save(fig, "6_3_weight_change_over_time"))
    plt.close(fig)

    # --- 6.4: sharpness against weights --------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True, constrained_layout=True)
    xs = (("pres_distance_pct", "distance from trained (%)", "rho_distance"),
          ("pres_drive_spread_pct", "spread of the cells' total input change (%)", "rho_spread"),
          (None, "plasticity time (s)", "rho_time"))
    for x, (key, xlabel, rho) in zip(ax, xs):
        for v in PLASTIC:
            xv = a["pres_t_s"] if key is None else a[f"{v}__{key}"]
            x.plot(xv, a[f"{v}__pres_dsigma_ms"], "o", ms=4, alpha=0.75, color=S.COLORS[v],
                   label=f"{S.SHORT[v]}: ρ = {float(a[f'{v}__{rho}']):+.2f}")
        x.axhline(0, color=S.COLORS["frozen"], lw=1.2)
        x.set(xlabel=xlabel)
        x.legend(fontsize=7.5, loc="best")
    ax[0].set(ylabel="σ − σ frozen, per presentation (ms)", title="Width change against weight distance")
    ax[1].set(title="… against uneven input change")
    ax[2].set(title="… against time (the shared trend)")
    S.label_panels(ax)
    fig.suptitle(f"6.4  PING ({stream}): does volley width follow the weight change? "
                 "(one dot per 200-ms presentation; Spearman ρ)", fontsize=11)
    paths.append(S.save(fig, "6_4_sharpness_vs_weights"))
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stream", choices=list(SECTION3), default="ten_digits")
    parser.add_argument("--cache", choices=["section3", "here"], default="section3",
                        help="where part 3's runs are: section 3's folder (default) or part 3's own cache")
    parser.add_argument("--bin-ms", type=float, default=0.1, help="histogram bin for the fit (>= 0.1 ms, the step)")
    parser.add_argument("--min-spikes", type=int, default=20, help="fewest E spikes for a cycle to be fitted")
    parser.add_argument("--plots-only", action="store_true", help="figures from the saved file, no fitting")
    args = parser.parse_args()
    if args.bin_ms < 0.1 - 1e-9:
        parser.error("--bin-ms below 0.1 ms is finer than the simulation step")

    out = OUT / f"{args.stream}.npz"
    if args.plots_only:
        if not out.is_file():
            sys.exit(f"No saved result at {out}; run without --plots-only first.")
        with np.load(out) as d:
            arrays = {k: d[k] for k in d.files}
        meta = json.loads(out.with_suffix(".json").read_text())
    else:
        tick = time.perf_counter()
        arrays, meta = analyse(args.stream, args.cache, args.bin_ms, args.min_spikes)
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **arrays)
        out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
        print(f"\nSaved {out} ({(time.perf_counter() - tick) / 60:.1f} min)")
    print_summary(meta)
    print("\nFigures:")
    for p in make_figures(arrays, meta):
        print("  ", p)


if __name__ == "__main__":
    main()
