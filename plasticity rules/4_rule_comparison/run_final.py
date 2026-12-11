"""The data behind final_figures.ipynb: 50 s of plasticity in PING and COBA, van Rossum + ADS at 10x.

Nothing is simulated. Everything comes from runs that are already saved:

  Part 4's summary    4_long/ten_digits.npz / .json
                      accuracy every 5 s (500 test images); E (and I) rate, rhythmicity,
                      spectral peak and ISI CV per 1-s block; weight histograms every 5 s;
                      weight change after every 200-ms presentation; the rule parameters (w*).
  Part 4b's summary   4_long/slow_ads_ten_digits.npz / .json
                      the same for van Rossum STDP + ADS with ADS at 10x (the papers' order:
                      ADS slower than STDP). It replaces part 4's ADS at 100x everywhere here.
  Part 4d's summary   4_long/controls_ten_digits.npz / .json (optional, run_4d_controls.py)
                      van Rossum without noise, with and without the slow ADS. Used if present:
                      the variants vr_no_noise and vr_ads_slow_no_noise are then added everywhere.
  The saved runs      4_long/cache/ten_digits/<network>/<condition>.npz
                      every E and I spike over the 50 s, and the X->E weights every 5 s.

From the saved runs it computes what the summaries do not hold:
  rasters             the first and the last 250 ms (all cells; the notebook shows a subset)
  ISI histograms      pooled over cells, in the first and the last 2 s, 40 log bins 1-2000 ms
  spectra             E population rate in 1-ms bins, Welch (256-ms segments), first and last
                      2 s; part 3's function (common/measures.spectrum_measures, snnlab)
  volley width        PING only: a Gaussian per gamma cycle (part 6's method and code,
                      run_6_ping_sharpness.py), per 1-s block, against the frozen run
  convergence test    weight change 0-25 s against 25-50 s (size ratio and direction cosine)

The variants: frozen, vr (STDP), vr_ads_slow (STDP + ADS at 10x), gutig, calcium; and, once part 4d
has run, vr_no_noise and vr_ads_slow_no_noise (the same two van Rossum variants without his noise).

From the repository root (about 2-5 min; snnlab is needed for the spectra only):

    uv run python "plasticity rules/4_rule_comparison/run_final.py"

Output: data/4_rule_comparison/final/ten_digits.npz / .json. Then open final_figures.ipynb.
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
sys.path.insert(0, str(FOLDER / "common"))

LONG = FOLDER / "data" / "4_rule_comparison" / "4_long"
OUT = FOLDER / "data" / "4_rule_comparison" / "final"
NETWORKS = ("ping", "coba")
SIZES = {"E": 1024, "I": 256}
# final name -> (condition file in the cache, summary it comes from)
VARIANTS = {
    "frozen": ("frozen", "part4"),
    "vr": ("vr", "part4"),
    "vr_ads_slow": ("vr_cell_slow", "part4b"),
    "gutig": ("gutig", "part4"),
    "calcium": ("calcium", "part4"),
}
# part 4d (run_4d_controls.py): added when its summary holds them, in this order of the figures
OPTIONAL = {
    "vr_no_noise": ("vr_no_noise", "part4d"),
    "vr_ads_slow_no_noise": ("vr_cell_slow_no_noise", "part4d"),
}
ORDER = ("frozen", "vr", "vr_no_noise", "vr_ads_slow", "vr_ads_slow_no_noise", "gutig", "calcium")

RASTER_MS = 250.0  # raster windows: the first and the last 250 ms
WINDOW_MS = 2000.0  # ISI and spectrum windows: the first and the last 2 s
ISI_EDGES_MS = np.logspace(0, np.log10(2000), 41)  # = common/measures.ISI_EDGES_MS
CONVERGENCE_S = (0, 25, 50)  # weights compared over 0-25 s and 25-50 s
SUMMARY_KEYS = (
    "acc", "acc_per_digit",
    "block_E_rate_hz", "block_E_rhythm_contrast", "block_E_spectral_peak_hz", "block_E_isi_cv_mean",
    "block_I_rate_hz", "block_I_rhythm_contrast", "block_I_spectral_peak_hz", "block_I_isi_cv_mean",
    "w_hist_log", "w_mean", "w_median", "w_p99", "w_corr", "w_rel_abs_change",
    "w_rel_abs_change_per_presentation", "w_rel_net_change_per_presentation",
    "w_correlation_per_presentation",
)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_summaries(stream):
    """Part 4's and 4b's summaries (arrays and metadata), and part 4d's if it has run."""
    out = {}
    path = LONG / f"controls_{stream}.npz"
    if path.is_file():
        with np.load(path) as d:
            out["part4d"] = ({k: d[k] for k in d.files}, json.loads(path.with_suffix(".json").read_text()))
    for name, stem in (("part4", stream), ("part4b", f"slow_ads_{stream}")):
        path = LONG / f"{stem}.npz"
        if not path.is_file():
            sys.exit(f"Missing {path}. Make it with run_4_long.py (part4) or run_4b_slow_ads.py (part4b); "
                     "both load their saved runs, so this only re-analyses.")
        with np.load(path) as d:
            arrays = {k: d[k] for k in d.files}
        out[name] = (arrays, json.loads(path.with_suffix(".json").read_text()))
    return out


def load_run(stream, net, condition, keys):
    """Only the arrays we need from one saved 50-s run."""
    path = LONG / "cache" / stream / net / f"{condition}.npz"
    if not path.is_file():
        sys.exit(f"Missing the saved run {path}.\nIt is made by run_4_long.py (run_4b_slow_ads.py for "
                 "vr_cell_slow, run_4d_controls.py for the runs without noise); with the cache in place they "
                 "load instead of simulating.")
    with np.load(path) as d:
        return {k: d[k] for k in keys if k in d.files}


# ---------------------------------------------------------------------------
# Measures from the spikes
# ---------------------------------------------------------------------------


def window(times, cells, start, stop):
    keep = (times >= start) & (times < stop)
    return times[keep], cells[keep]


def pooled_isis(times_ms, cells, start, stop):
    """Interspike intervals (ms) inside [start, stop), pooled over cells, and the mean CV over
    cells with at least three intervals (part 3's run_3_networks.pooled_isis)."""
    t, c = window(np.asarray(times_ms, float), np.asarray(cells, np.int64), start, stop)
    order = np.lexsort((t, c))
    t, c = t[order], c[order]
    same = c[1:] == c[:-1]
    isis, owner = np.diff(t)[same], c[1:][same]
    cvs = [isis[owner == k].std() / isis[owner == k].mean()
           for k in np.unique(owner) if (owner == k).sum() >= 3]
    return isis, (float(np.mean(cvs)) if cvs else float("nan"))


def spectrum(times_ms, cells, start, stop, n_cells):
    """Part 3's spectrum of the population rate (snnlab, via common/measures)."""
    import measures as ms

    cfg = ms.SETTINGS
    raster = ms.dense_raster(np.asarray(times_ms), np.asarray(cells), start, stop, cfg["dt_ms"], n_cells)
    peak, spec = ms.spectrum_measures(raster, cfg)
    if spec.get("status") != "ok":
        return None, None, None
    return (np.asarray(spec["frequencies_hz"], float), np.asarray(spec["power"], float),
            np.nan if peak["spectral_peak_hz"] is None else float(peak["spectral_peak_hz"]))


def convergence(w_a, w_b, w_c, present):
    """Change a->b against change b->c on the existing synapses: size ratio and direction cosine."""
    d1, d2 = (w_b - w_a)[present], (w_c - w_b)[present]
    norm = np.linalg.norm(d1) * np.linalg.norm(d2)
    scale = w_a[present].mean()
    return dict(ratio=float(np.abs(d2).mean() / max(np.abs(d1).mean(), 1e-30)),
                cosine=float(d1 @ d2 / norm) if norm > 0 else float("nan"),
                first_pct=float(100 * np.abs(d1).mean() / scale),
                second_pct=float(100 * np.abs(d2).mean() / scale))


def spearman(x, y):
    from scipy.stats import spearmanr

    ok = ~(np.isnan(x) | np.isnan(y))
    return float(spearmanr(x[ok], y[ok])[0]) if ok.sum() > 3 else float("nan")


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------


def analyse(stream, bin_ms, min_spikes):
    import run_6_ping_sharpness as r6  # part 6: cycles and Gaussian fits

    summaries = load_summaries(stream)
    p4, meta4 = summaries["part4"]
    p4b, meta4b = summaries["part4b"]
    p4d, meta4d = summaries.get("part4d", ({}, {"networks": {}}))
    variants = dict(VARIANTS)
    for v, (condition, source) in OPTIONAL.items():
        if all(f"{n}__{v}__acc" in p4d for n in NETWORKS):
            variants[v] = (condition, source)
    variants = {v: variants[v] for v in ORDER if v in variants}
    plastic = tuple(v for v in variants if v != "frozen")
    print("variants:", ", ".join(variants), "" if "part4d" in summaries else "(part 4d not run: no runs without noise)",
          flush=True)
    arrays = {k: p4[k] for k in ("acc_t_s", "snap_t_s", "weight_edges_log")}
    arrays["isi_edges_ms"] = ISI_EDGES_MS
    duration_ms = 1000 * float(meta4["duration_s"])
    block_s = 1.0
    n_blocks = int(round(meta4["duration_s"] / block_s))
    arrays["block_t_s"] = (np.arange(n_blocks) + 0.5) * block_s
    meta = dict(stream=stream, duration_s=meta4["duration_s"], test_images=meta4["test_images"],
                variants=list(variants), conditions={v: c for v, (c, _) in variants.items()},
                raster_ms=RASTER_MS, window_ms=WINDOW_MS, isi_bins=len(ISI_EDGES_MS) - 1,
                width=dict(bin_ms=bin_ms, min_spikes=min_spikes, volley_gap_ms=r6.VOLLEY_GAP_MS,
                           burst_gap_ms=r6.BURST_GAP_MS, bootstraps=r6.BOOTSTRAPS, block_s=block_s),
                convergence_s=CONVERGENCE_S, networks={},
                sources=dict(part4=str(LONG / f"{stream}.npz"), part4b=str(LONG / f"slow_ads_{stream}.npz"),
                             part4d=str(LONG / f"controls_{stream}.npz") if "part4d" in summaries else None,
                             runs=str(LONG / "cache" / stream)))
    rng = np.random.default_rng(r6.SEED)

    for net in NETWORKS:
        params = dict(meta4["networks"][net]["parameters"])
        params["scaling_slow_ads"] = meta4b["networks"][net]["parameters"]
        meta["networks"][net] = dict(label=meta4["networks"][net]["label"], parameters=params, variants={})
        print(f"\n{meta4['networks'][net]['label']}", flush=True)
        cycles = {}
        for v, (condition, source) in variants.items():
            tick = time.perf_counter()
            key = f"{net}__{v}__"
            # 1. reused: the summaries
            src = {"part4": p4, "part4b": p4b, "part4d": p4d}[source]
            for k in SUMMARY_KEYS:
                full = f"{net}__{v}__{k}"
                if full in src:
                    arrays[key + k] = src[full]
            if source == "part4":
                acc = meta4["networks"][net]["conditions"][v]["accuracy"]
            elif source == "part4b":
                acc = meta4b["networks"][net]["accuracy"]
            else:
                acc = meta4d["networks"][net]["conditions"][v]["accuracy"]
            # 2. from the saved run: spikes, and three weight snapshots
            snaps = [f"w_snapshot_{int(round(s * 5)):03d}" for s in CONVERGENCE_S]
            run = load_run(stream, net, condition,
                           ("E_time_ms", "E_cell", "I_time_ms", "I_cell", "input_sha", *snaps))
            if v == "frozen":
                frozen_sha = run["input_sha"]
            elif not np.array_equal(run["input_sha"], frozen_sha):
                sys.exit(f"{net}/{condition}: input spikes differ from the frozen run; not comparable.")
            pops = [p for p in ("E", "I") if f"{p}_time_ms" in run]
            for name, (a, b) in (("start", (0.0, RASTER_MS)), ("end", (duration_ms - RASTER_MS, duration_ms))):
                for p in pops:
                    t, c = window(run[f"{p}_time_ms"], run[f"{p}_cell"], a, b)
                    arrays[key + f"raster_{p}_t_{name}"] = t.astype(np.float32)
                    arrays[key + f"raster_{p}_c_{name}"] = c.astype(np.int16)
            for name, (a, b) in (("start", (0.0, WINDOW_MS)), ("end", (duration_ms - WINDOW_MS, duration_ms))):
                for p in pops:
                    isis, cv = pooled_isis(run[f"{p}_time_ms"], run[f"{p}_cell"], a, b)
                    arrays[key + f"isi_hist_{p}_{name}"] = np.histogram(isis, ISI_EDGES_MS)[0]
                    arrays[key + f"isi_cv_{p}_{name}"] = np.array(cv)
                f, power, peak = spectrum(run["E_time_ms"], run["E_cell"], a, b, SIZES["E"])
                if f is not None:
                    arrays[key + f"spec_f_{name}"], arrays[key + f"spec_p_{name}"] = f, power
                    arrays[key + f"spec_peak_hz_{name}"] = np.array(peak)
            # volley width (PING: the network with gamma cycles and an I population)
            if "I" in pops:
                c = r6.sharpness(run, bin_ms, min_spikes)
                cycles[v] = c
                t, s = c["cycle_t_ms"], c["cycle_sigma_ms"]
                arrays[key + "cycle_t_ms"], arrays[key + "cycle_sigma_ms"] = t, s
                arrays[key + "cycle_r2"] = c["cycle_r2"]
                arrays[key + "block_sigma_ms"] = r6.per_window(t, s, 1000 * block_s, n_blocks)
                arrays[key + "block_cycles_per_s"] = r6.per_window(t, np.ones_like(t), 1000 * block_s, n_blocks,
                                                                   np.sum) / block_s
            # convergence test (plastic runs)
            conv = None
            if v != "frozen" and all(s in run for s in snaps):
                w = [run[s].astype(np.float64) for s in snaps]
                conv = convergence(*w, present=w[0] > 0)
                for k2, val in conv.items():
                    arrays[key + f"conv_{k2}"] = np.array(val)
            meta["networks"][net]["variants"][v] = dict(condition=condition, source=source, accuracy=acc,
                                                       convergence=conv)
            extra = ""
            if v in cycles:
                extra = (f", {np.isfinite(cycles[v]['cycle_sigma_ms']).sum()} cycles fitted "
                         f"(median sigma {np.nanmedian(cycles[v]['cycle_sigma_ms']):.3f} ms)")
            print(f"  {v:22s} <- {condition}.npz ({source}): accuracy {acc[0]:.1f} -> {acc[-1]:.1f} %{extra} "
                  f"[{time.perf_counter() - tick:4.1f} s]", flush=True)

        # each rule's volley width against the frozen run, and against its weight change
        if cycles:
            tf, sf = cycles["frozen"]["cycle_t_ms"], cycles["frozen"]["cycle_sigma_ms"]
            bf = np.floor(tf / (1000 * block_s)).astype(int)
            for v in plastic:
                key = f"{net}__{v}__"
                t, s = cycles[v]["cycle_t_ms"], cycles[v]["cycle_sigma_ms"]
                b = np.floor(t / (1000 * block_s)).astype(int)
                arrays[key + "block_dsigma_ms"] = arrays[key + "block_sigma_ms"] - arrays[f"{net}__frozen__block_sigma_ms"]
                ci = np.array([r6.bootstrap_delta(s[b == k], sf[bf == k], rng) for k in range(n_blocks)])
                arrays[key + "block_dsigma_lo_ms"], arrays[key + "block_dsigma_hi_ms"] = ci[:, 0], ci[:, 1]
                # weight distance in the middle of every 1-s block (boundaries every 200 ms)
                dist = 100 * arrays[key + "w_rel_abs_change_per_presentation"]
                per_block = int(round(block_s / 0.2))
                mid = np.array([dist[k * per_block: (k + 1) * per_block + 1].mean() for k in range(n_blocks)])
                arrays[key + "block_distance_pct"] = mid
                rho = dict(distance=spearman(arrays[key + "block_dsigma_ms"], mid),
                           time=spearman(arrays[key + "block_dsigma_ms"], arrays["block_t_s"]))
                arrays[key + "rho_distance"], arrays[key + "rho_time"] = np.array(rho["distance"]), np.array(rho["time"])
                meta["networks"][net]["variants"][v]["width_rho"] = rho
    return arrays, meta


def print_summary(meta):
    print("\nSummary (50 s). Accuracy in %, of 500 test images; convergence: change 25-50 s against 0-25 s.")
    for net, info in meta["networks"].items():
        p = info["parameters"]
        print(f"\n{info['label']}: w* = {p['w_star_us']:.4f} uS (rate-weighted mean of the existing trained weights), "
              f"largest trained weight {p['w_max_trained_us']:.3f} uS")
        print(f"  {'variant':22s} {'acc 0 s':>8s} {'acc 50 s':>9s} {'|dw| 0-25 s':>12s} {'|dw| 25-50 s':>13s} "
              f"{'ratio':>6s} {'cosine':>7s}")
        for v, row in info["variants"].items():
            line = f"  {v:22s} {row['accuracy'][0]:8.1f} {row['accuracy'][-1]:9.1f}"
            c = row.get("convergence")
            if c:
                line += (f" {c['first_pct']:10.1f} % {c['second_pct']:11.1f} % {c['ratio']:6.2f} "
                         f"{c['cosine']:+7.2f}")
            print(line)
    print("\n  |dw|: mean |change| of the existing synapses, as % of their trained mean.")
    print("  ratio < 1 with cosine > 0: slowing down in one direction (converging); ratio ~ 1, cosine ~ 1: steady")
    print("  drift; cosine ~ 0: noise-like; cosine < 0: later changes undo earlier ones (pulled back).")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stream", choices=["ten_digits", "one_digit"], default="ten_digits")
    parser.add_argument("--bin-ms", type=float, default=0.1, help="volley-width histogram bin (>= 0.1 ms)")
    parser.add_argument("--min-spikes", type=int, default=20, help="fewest E spikes for a cycle to be fitted")
    args = parser.parse_args()
    if args.bin_ms < 0.1 - 1e-9:
        parser.error("--bin-ms below 0.1 ms is finer than the simulation step")
    tick = time.perf_counter()
    arrays, meta = analyse(args.stream, args.bin_ms, args.min_spikes)
    meta["saved"] = time.strftime("%Y-%m-%d %H:%M:%S")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{args.stream}.npz"
    np.savez_compressed(out, **arrays)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print_summary(meta)
    print(f"\nSaved {out} ({(time.perf_counter() - tick) / 60:.1f} min). Now open final_figures.ipynb.")


if __name__ == "__main__":
    main()
