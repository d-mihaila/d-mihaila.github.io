"""Volley widths (PING) and weight steps (PING, COBA) over the whole of part 7's runs, for final_figures.ipynb.

Everything else the final figures draw is already in part 7's summaries
(data/4_rule_comparison/7_steady/<network>.npz / .json): accuracy, E (and I) rate, rhythmicity,
ISI CV and ISI histograms per 1-s block, weight histograms, pull, scatter, the speed of the weights
and the tracked synapses. The width of the gamma volleys needs every E and I spike, so this script
reads the saved runs: part 4's 0-50 s (4_long/cache/ten_digits/ping/<condition>.npz) and part 7's
50-s segments after it (7_steady/cache/full/ping/<condition>__<start>-<end>s.npz). Nothing is
simulated.

Volley width: part 6's method and code (run_6_ping_sharpness.py). The I volleys are the cycle
clock (I spikes < 0.5 ms apart: one volley; volleys < 4 ms apart: one burst = one cycle). Every E
spike belongs to the cycle whose burst comes next; its lag is its time minus the burst's first I
volley. Each cycle with at least --min-spikes E spikes: a Gaussian fitted to the lag histogram
(0.1-ms bins); sigma is the spread of the E cells' threshold crossings before inhibition stops
them (small = sharp volley). The first cycle of every saved piece (0-50 s, then each 50-s
segment) is dropped: it has no burst before it, because every piece restarts the network at rest.

COBA has no I population and no gamma clock: no volley width.

Weight steps (both networks): the X->E matrix every 10 s (0, 10, 20, ... s to the end of each run;
part 4 saved it every 5 s, part 7 every 10 s), and between consecutive 10-s marks, over the
existing synapses:
  step       mean |w(t) - w(t - 10 s)|, in % of the trained mean weight: how much the weights still move
  drift      mean (w(t) - w(t - 10 s)), in % of the trained mean: net up or down
  cosine     between the change in one 10-s window and the change in the window before it:
             > 0 the weights keep drifting the same way; ~0 they only jitter (noise, each image);
             < 0 later changes undo earlier ones (fluctuation around a steady state)
  ratio_50   mean |w(t) - w(t - 50 s)| / mean |w(t) - w(t - 10 s)|: has more built up in 50 s than in
             10 s? ~1 no (the weights fluctuate around a steady state); ~2.2 (= sqrt 5) a random walk;
             up to 5 a steady drift
Every window has the same length, so the measures are comparable over the whole run (part 7's own
speed is between consecutive snapshots, whose spacing changes).

Summaries per variant: the median sigma in every 1-s block, the number of fitted cycles per s,
and, against the frozen network on the same input, the difference of the medians per 5-s window
with a 95 % bootstrap interval (cycles resampled).

From the repository root (a few minutes, NumPy and SciPy only):

    uv run python "plasticity rules/4_rule_comparison/run_final_steady.py"

Every saved piece's cycles are kept in data/4_rule_comparison/final/volleys_cache/, so a stopped
run resumes, and --budget-s N stops after about N seconds (call it again to continue).

Output: data/4_rule_comparison/final/steady_volleys_ping.npz and steady_weights_<network>.npz (/ .json).
Then open final_figures.ipynb.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeout  # not the builtin before Python 3.11
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent
sys.path.insert(0, str(HERE))

DATA = FOLDER / "data" / "4_rule_comparison"
NETWORK = "ping"
# final variant -> cache condition (style.CONDITION; the read-only ones end at 50 s)
CONDITION = {"frozen": "frozen", "vr": "vr", "vr_no_noise": "vr_no_noise", "vr_ads": "vr_cell",
             "vr_ads_no_noise": "vr_cell_no_noise", "gutig": "gutig", "gutig_x2p5": "gutig_x2p5",
             "gutig_x5": "gutig_x5", "calcium": "calcium"}
FINAL = ("vr", "vr_no_noise", "vr_ads", "vr_ads_no_noise", "gutig", "gutig_x2p5", "gutig_x5", "calcium")
STEP_S = 10.0  # the weight-step windows (part 7 saved the weights every 10 s)
BLOCK_S = 1.0
WINDOW_S = 5.0  # the windows of the frozen comparison
SEED = 7000


def parts(data, variant, end_s, network=NETWORK):
    """[(offset ms, path)] of the saved pieces of one run: part 4's 0-50 s, then part 7's segments."""
    condition = CONDITION[variant]
    out = [(0.0, data / "4_long" / "cache" / "ten_digits" / network / f"{condition}.npz")]
    start = 50
    while start < end_s:
        stop = start + 50
        out.append((1000.0 * start, data / "7_steady" / "cache" / "full" / network / f"{condition}__{start}-{stop}s.npz"))
        start = stop
    missing = [str(p) for _, p in out if not p.is_file()]
    if missing:
        raise FileNotFoundError("missing saved runs: " + ", ".join(missing))
    return out


def piece_cycles(job):
    """Per-cycle arrays of one saved piece (cached; run in a worker)."""
    path, offset, cache, bin_ms, min_spikes = job
    cache = Path(cache)
    key = dict(source=str(path), offset_ms=offset, bin_ms=bin_ms, min_spikes=min_spikes,
               size=Path(path).stat().st_size, version="volleys/v1")
    if cache.is_file() and cache.with_suffix(".json").is_file() and json.loads(cache.with_suffix(".json").read_text()) == key:
        with np.load(cache) as d:
            return str(path), {k: d[k] for k in d.files}, 0.0
    import run_6_ping_sharpness as r6

    tick = time.perf_counter()
    with np.load(path) as d:
        run = {"E_time_ms": d["E_time_ms"], "I_time_ms": d["I_time_ms"]}
    c = r6.sharpness(run, bin_ms, min_spikes)
    keep = np.arange(len(c["cycle_t_ms"])) > 0  # drop the first cycle of the piece
    c = {k: v[keep] for k, v in c.items()}
    c["cycle_t_ms"] = c["cycle_t_ms"] + offset
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **c)
    cache.with_suffix(".json").write_text(json.dumps(key))
    return str(path), c, time.perf_counter() - tick


def weight_at(data, network, variant, t_s):
    """The X->E matrix (uS) of a run at t_s (a multiple of 10 s), from its saved pieces."""
    condition = CONDITION[variant]
    if t_s <= 50:
        path = data / "4_long" / "cache" / "ten_digits" / network / f"{condition}.npz"
        key = f"w_snapshot_{int(round(t_s / 0.2)):03d}"
    else:
        start = 50 * int(np.ceil(t_s / 50) - 1)
        path = data / "7_steady" / "cache" / "full" / network / f"{condition}__{start}-{start + 50}s.npz"
        key = f"w_snapshot_{int(round((t_s - start) / 0.2)):03d}"
    with np.load(path) as d:
        return d[key].astype(np.float64)


def weight_steps(job):
    """Step, drift and direction cosine of the weights in consecutive 10-s windows (run in a worker)."""
    data, network, variant, end_s = job
    tick = time.perf_counter()
    grid = np.arange(0.0, end_s + 1e-9, STEP_S)
    w0 = weight_at(Path(data), network, variant, 0.0)
    present = w0 > 0
    scale = w0[present].mean()
    prev_w, prev_d = w0[present], None
    history = {0.0: prev_w}
    step, drift, cosine, ratio_50 = [], [], [], []
    for t in grid[1:]:
        w = weight_at(Path(data), network, variant, t)[present]
        d = w - prev_w
        back = history.get(round(t - 50.0, 6))
        ratio_50.append(np.abs(w - back).mean() / np.abs(d).mean() if back is not None and np.abs(d).mean() > 0 else np.nan)
        history[round(t, 6)] = w
        history.pop(round(t - 50.0, 6), None)
        step.append(100 * np.abs(d).mean() / scale)
        drift.append(100 * d.mean() / scale)
        if prev_d is None:
            cosine.append(np.nan)
        else:
            norm = np.linalg.norm(d) * np.linalg.norm(prev_d)
            cosine.append(float(d @ prev_d / norm) if norm > 0 else np.nan)
        prev_w, prev_d = w, d
    return network, variant, dict(step_t_s=grid[1:] - STEP_S / 2, step_pct=np.array(step), drift_pct=np.array(drift),
                                  cosine=np.array(cosine), ratio_50=np.array(ratio_50)), time.perf_counter() - tick


def per_block(t_ms, values, block_ms, n, stat=np.nanmedian):
    idx = np.floor(t_ms / block_ms).astype(int)
    res = np.full(n, np.nan)
    for k in range(n):
        sel = values[(idx == k) & ~np.isnan(values)]
        if sel.size:
            res[k] = stat(sel)
    return res


def bootstrap_delta(a, f, rng, n_boot=2000):
    """95 % interval of median(a) - median(f), cycles resampled independently."""
    a, f = a[~np.isnan(a)], f[~np.isnan(f)]
    if a.size < 5 or f.size < 5:
        return np.nan, np.nan
    da = np.median(rng.choice(a, (n_boot, a.size)), axis=1)
    df = np.median(rng.choice(f, (n_boot, f.size)), axis=1)
    return tuple(np.percentile(da - df, [2.5, 97.5]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DATA, help="data/4_rule_comparison (default: next to this folder)")
    parser.add_argument("--bin-ms", type=float, default=0.1, help="lag-histogram bin (>= 0.1 ms, the simulation step)")
    parser.add_argument("--min-spikes", type=int, default=20, help="fewest E spikes for a cycle to be fitted")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget-s", type=float, default=None, help="stop after about this many seconds (resumable)")
    parser.add_argument("--only", choices=("weights", "volleys"), default=None, help="only one of the two outputs")
    args = parser.parse_args()
    started = time.perf_counter()
    if args.only != "volleys":
        write_weight_steps(args)
    if args.only == "weights":
        return
    meta7 = json.loads((args.data / "7_steady" / f"{NETWORK}.json").read_text())
    ends = {v: float(info["end_s"]) for v, info in meta7["variants"].items() if v in CONDITION}
    variants = [v for v in CONDITION if v in ends]
    print(f"PING volley widths: {', '.join(f'{v} ({ends[v]:g} s)' for v in variants)}", flush=True)
    cache_dir = args.data / "final" / "volleys_cache"
    pieces = {v: parts(args.data, v, ends[v]) for v in variants}
    jobs = [(str(path), offset, str(cache_dir / f"{v}__{offset / 1000:g}s.npz"), args.bin_ms, args.min_spikes)
            for v in variants for offset, path in pieces[v]]
    done = {}
    pool = ProcessPoolExecutor(max_workers=args.workers)
    futures = [pool.submit(piece_cycles, j) for j in jobs]
    try:
        for f in as_completed(futures, timeout=args.budget_s):
            path, c, seconds = f.result()
            done[path] = c
            if seconds:
                print(f"  {Path(path).parent.name}/{Path(path).name}: {len(c['cycle_t_ms'])} cycles [{seconds:.0f} s]", flush=True)
    except FuturesTimeout:
        print(f"budget of {args.budget_s:g} s used: {len(done)} of {len(jobs)} pieces done and cached; "
              "call again to continue", flush=True)
        os._exit(3)  # do not wait for the pieces still running
    pool.shutdown()
    cycles = {}
    for v in variants:
        rows = [done[str(path)] for _, path in pieces[v]]
        cycles[v] = c = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        print(f"  {v:16s} {len(c['cycle_t_ms']):6d} cycles, {np.isfinite(c['cycle_sigma_ms']).sum():6d} fitted, median sigma "
              f"{np.nanmedian(c['cycle_sigma_ms']):.3f} ms, median R2 {np.nanmedian(c['cycle_r2']):.2f}", flush=True)
    arrays = {}
    rng = np.random.default_rng(SEED)
    frozen = cycles["frozen"]
    for v, c in cycles.items():
        key = f"{v}__"
        n_blocks = int(round(ends[v] / BLOCK_S))
        for k in ("t_ms", "sigma_ms", "r2", "n_e", "length_ms", "sigma_iqr_ms"):
            arrays[key + f"cycle_{k}"] = c[f"cycle_{k}"].astype(np.float32)
        arrays[key + "block_sigma_ms"] = per_block(c["cycle_t_ms"], c["cycle_sigma_ms"], 1000 * BLOCK_S, n_blocks)
        arrays[key + "block_sigma_iqr_ms"] = per_block(c["cycle_t_ms"], c["cycle_sigma_iqr_ms"], 1000 * BLOCK_S, n_blocks)
        arrays[key + "block_cycles_per_s"] = per_block(c["cycle_t_ms"], np.isfinite(c["cycle_sigma_ms"]).astype(float),
                                                       1000 * BLOCK_S, n_blocks, np.sum) / BLOCK_S
        if v == "frozen":
            continue
        n_win = int(round(ends[v] / WINDOW_S))
        wv = np.floor(c["cycle_t_ms"] / (1000 * WINDOW_S)).astype(int)
        wf = np.floor(frozen["cycle_t_ms"] / (1000 * WINDOW_S)).astype(int)
        delta, lo, hi = np.full(n_win, np.nan), np.full(n_win, np.nan), np.full(n_win, np.nan)
        for k in range(n_win):
            a, f = c["cycle_sigma_ms"][wv == k], frozen["cycle_sigma_ms"][wf == k]
            if np.isfinite(a).sum() >= 5 and np.isfinite(f).sum() >= 5:
                delta[k] = np.nanmedian(a) - np.nanmedian(f)
                lo[k], hi[k] = bootstrap_delta(a, f, rng)
        arrays[key + "window_dsigma_ms"], arrays[key + "window_dsigma_lo_ms"] = delta, lo
        arrays[key + "window_dsigma_hi_ms"] = hi
    arrays["window_t_s"] = (np.arange(int(round(max(ends.values()) / WINDOW_S))) + 0.5) * WINDOW_S
    meta = dict(network=NETWORK, variants=variants, end_s=ends, block_s=BLOCK_S, window_s=WINDOW_S,
                bin_ms=args.bin_ms, min_spikes=args.min_spikes, bootstraps=2000, seed=SEED,
                first_cycle_of_each_piece="dropped", source_7=str(args.data / "7_steady"),
                saved=time.strftime("%Y-%m-%d %H:%M:%S"))
    out = args.data / "final" / f"steady_volleys_{NETWORK}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"saved {out} ({(time.perf_counter() - started) / 60:.1f} min)", flush=True)


def write_weight_steps(args):
    """steady_weights_<network>.npz: the 10-s weight steps of every final variant (both networks)."""
    jobs, ends = [], {}
    for network in ("ping", "coba"):
        meta7 = json.loads((args.data / "7_steady" / f"{network}.json").read_text())
        ends[network] = {v: float(meta7["variants"][v]["end_s"]) for v in FINAL if v in meta7["variants"]}
        jobs += [(str(args.data), network, v, e) for v, e in ends[network].items()]
    out = {n: {} for n in ends}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for network, variant, r, seconds in pool.map(weight_steps, jobs):
            for k, v in r.items():
                out[network][f"{variant}__{k}"] = v
            print(f"  {network} {variant:16s} weight steps: last 10 s {r['step_pct'][-1]:.2f} % of the trained mean, "
                  f"cosine {r['cosine'][-1]:+.2f}, 50 s / 10 s {r['ratio_50'][-1]:.2f} [{seconds:.0f} s]", flush=True)
    for network, arrays in out.items():
        path = args.data / "final" / f"steady_weights_{network}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        path.with_suffix(".json").write_text(json.dumps(dict(network=network, step_s=STEP_S, end_s=ends[network],
                                                             saved=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
        print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
