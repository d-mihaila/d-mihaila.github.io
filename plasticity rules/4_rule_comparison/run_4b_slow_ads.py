"""Part 4b: van Rossum STDP + ADS with ADS slowed to 10x, for 50 s (the papers' ordering).

In parts 3 and 4, STDP runs 10x and ADS 100x faster than the papers. That makes ADS
about as fast as STDP, or faster: the reverse of van Rossum's design, where ADS is
10-30x slower than STDP. Here ADS gets the same 10x as STDP, so the ordering is the
paper's again. Everything else is van Rossum + cell ADS of part 4 (condition
"vr_cell"): same STDP parameters, same noise stream, same ADS goals (each cell's
frozen rate over the 50 s).

Time scales (order of magnitude; g = how much a cell's rate changes when all its
weights are scaled, ~20-50 Hz per unit of log-weight):

                     STDP (pull to w*)                      ADS (scaling)
    paper            ~100 s                                 settles ~1000 s, period ~3000 s, sensor 100 s
    parts 3-4        ~14 s (active pixels) to >= 70 s       ~10-25 s, sensor 1 s
    this script      as parts 3-4                           ~100-250 s, period ~300-450 s, sensor 10 s

So in 50 s the slow ADS only starts to act (about 10-20 % correction of a 5-Hz rate
error). That is the point: it shows what van Rossum's rule does in the networks when
the homeostasis is a slow background process, not a fast gain control.

It reuses run_4_long.py's stream, test images, presets and cache: the frozen runs (the
ADS goals) are shared, and only one new run per network is simulated
("vr_cell_slow"). It runs before or after run_4_long.py. Run it after, to compare with
part 4's van Rossum runs: it then also measures how close every cell stays to its goal
in those runs (read from the cache, not simulated). If you run it first, run it again
once part 4 is done (it then loads everything, ~1 min).

From the repository root:

    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_4b_slow_ads.py" --smoke   # 2 s
    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_4b_slow_ads.py"
    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_4b_slow_ads.py" --networks ping   # ~1.7 h

Runtime: two plastic runs (PING, COBA) side by side, 500,000 steps at ~12-14 ms
each: about 2 h, plus 10 accuracy tests per run.

Output:
    data/4_rule_comparison/4_long/slow_ads_<stream>.npz / .json   keys as part 4's, variant "vr_ads_slow"
    data/4_rule_comparison/4_long/weights/<stream>/<network>__vr_ads_slow.npz   w_0s, w_10s, w_50s
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_4_long as r4  # noqa: E402  (same stream, presets, cache and weight measures)

CONDITION = "vr_cell_slow"
VARIANT = "vr_ads_slow"
K_SCALING = 10.0  # = k_stdp: ADS as much faster than the paper as STDP is
SPEC = dict(
    rule="vanrossum",
    noise=True,
    homeostasis="cell",
    settings=dict(k_scaling=K_SCALING),
    label="van Rossum + cell homeostasis, ADS 10x (paper ordering)",
)
# Part 4's conditions this script compares with (read from the cache if saved)
REFERENCE = {"frozen": "frozen", "vr": "vr", "vr_ads": "vr_cell"}
WINDOW_PRESENTATIONS = 25  # 5 s: windows for each cell's rate against its goal


def setup(stream, preset, cache):
    """Part 4's setup, plus the slow-ADS condition (registered in every process)."""
    tn, exp = r4.setup(stream, preset, cache)
    tn.CONDITIONS[CONDITION] = SPEC
    return tn, exp


def _work(job):
    stream, preset, cache, network, condition, threads, rerun = job
    import torch

    torch.set_num_threads(threads)
    tn, exp = setup(stream, preset, cache)
    result, loaded, seconds = tn.run_condition(exp, network, condition, rerun=rerun)
    tick = time.perf_counter()
    tn.accuracy_for(exp, network, condition, result, rerun=rerun)
    return dict(network=network, condition=condition, loaded=loaded, minutes=seconds / 60,
                accuracy_minutes=(time.perf_counter() - tick) / 60, ms_per_step=float(result["ms_per_step"]))


def _run_jobs(jobs, workers):
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for f in as_completed([pool.submit(_work, j) for j in jobs]):
            r = f.result()
            rows.append(r)
            print(f"  {r['network']:5s} {r['condition']:12s} {'loaded' if r['loaded'] else 'simulated'} "
                  f"in {r['minutes']:6.1f} min ({r['ms_per_step']:5.2f} ms/step when simulated), "
                  f"accuracy {r['accuracy_minutes']:4.1f} min", flush=True)
    return rows


def cell_rate_error(per_cell, goals, pres_s):
    """How far the cells' rates are from their goals, in windows of 5 s.

    Mean over cells of |rate in the window - goal|, relative to the mean goal. The
    frozen run's value is the floor set by the images (different images, different
    rates); a value above it is the drift the rule adds and ADS has to remove.
    """
    n = len(per_cell)
    size = min(WINDOW_PRESENTATIONS, n)
    windows = n // size
    counts = per_cell[: windows * size].astype(float).reshape(windows, size, -1).sum(axis=1)
    rates = counts / (size * pres_s)
    t = (np.arange(windows) + 0.5) * size * pres_s
    return t, np.abs(rates - goals[None, :]).mean(axis=1) / goals.mean()


def _load_saved(exp, network, condition):
    """A saved run of part 4 straight from the cache, or None (never simulates)."""
    path = Path(exp.out) / network / f"{condition}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in ("per_cell_E", "input_sha") if k in d.files}


def analyse(stream, preset, cache, networks=r4.NETWORKS):
    import measures as ms

    tn, exp = setup(stream, preset, cache)
    points = exp.points
    snaps = list(exp.settings["snapshots"])
    pres_s = exp.nets[r4.NETWORKS[0]].proto["presentation_ms"] / 1000
    record_at = {s: int(round(s / pres_s)) for s in r4.RECORD_S[preset]}
    weights_dir = r4.OUT / "weights" / (f"{stream}_smoke" if preset.endswith("smoke") else stream)
    weights_dir.mkdir(parents=True, exist_ok=True)
    arrays = dict(acc_t_s=np.array([b * pres_s for b in points.values()]), snap_t_s=np.array(snaps) * pres_s,
                  weight_edges_log=tn.HIST_EDGES, weight_edges_lin=r4.LIN_EDGES)
    meta = dict(stream=stream, preset=preset, cache=str(cache), condition=CONDITION, variant=VARIANT,
                spec=SPEC, points=points, duration_s=exp.duration_s, networks={}, references_found={})
    for net_name in networks:
        net = exp.nets[net_name]
        initial = net.w_in
        frozen, _, _ = tn.run_condition(exp, net_name, "frozen")
        goals = frozen["per_cell_E"].sum(axis=0) / exp.duration_s  # the ADS goals
        result, loaded, _ = tn.run_condition(exp, net_name, CONDITION)
        pred = tn.accuracy_for(exp, net_name, CONDITION, result)
        key = f"{net_name}__{VARIANT}__"
        acc = [100.0 * float(np.mean(pred[p] == exp.test_y)) for p in points]
        arrays[key + "acc"] = np.array(acc)
        arrays[key + "acc_per_digit"] = np.array(
            [[100.0 * float(np.mean(pred[p][exp.test_y == d] == d)) for d in range(10)] for p in points])
        for pop, r in ms.presentation_rates(result, r4.SIZES).items():
            arrays[key + f"rate_{pop}"] = np.asarray(r, dtype=float)
        m = ms.stream_measures(result, r4.SIZES, block_presentations=exp.settings["block_presentations"])
        for pop in net.pops:
            for k in ("rate_hz", "rhythm_contrast", "spectral_peak_hz", "isi_cv_mean"):
                arrays[key + f"block_{pop}_{k}"] = np.asarray(m[pop][k], dtype=float)
        stats = [r4.weight_stats(result[f"w_snapshot_{b:03d}"].astype(np.float64), initial, tn.HIST_EDGES)
                 for b in snaps]
        for k in stats[0]:
            arrays[key + f"w_{k}"] = np.array([s[k] for s in stats])
        for k in ("w_mean_existing", "w_std_existing", "w_rel_abs_change", "w_rel_net_change", "w_correlation"):
            if k in result:
                arrays[key + k + "_per_presentation"] = np.asarray(result[k], dtype=float)
        # each cell's rate against its goal: this run, and part 4's runs if saved
        t_win, err = cell_rate_error(result["per_cell_E"], goals, pres_s)
        arrays["cell_error_t_s"] = t_win
        arrays[key + "cell_rate_error"] = err
        found = []
        for variant, condition in REFERENCE.items():
            saved = frozen if condition == "frozen" else _load_saved(exp, net_name, condition)
            if saved is None or not np.array_equal(saved["input_sha"], frozen["input_sha"]):
                continue
            arrays[f"{net_name}__{variant}__cell_rate_error"] = cell_rate_error(saved["per_cell_E"], goals, pres_s)[1]
            found.append(variant)
        meta["references_found"][net_name] = found
        # the record of the changed weights
        record = {"w_0s": initial.astype(np.float32)}
        for s, b in record_at.items():
            record[f"w_{s}s"] = np.asarray(result[f"w_snapshot_{b:03d}"], dtype=np.float32)
        np.savez_compressed(weights_dir / f"{net_name}__{VARIANT}.npz", **record)
        meta["networks"][net_name] = dict(label=net.label, loaded=bool(loaded), accuracy=acc,
                                          parameters=tn.condition_params(exp, net_name, CONDITION)["scaling"])
        print(f"  {net.label:5s} {VARIANT}: accuracy " + " ".join(f"{a:.1f}" for a in acc)
              + f" % | at the end: weight corr {stats[-1]['corr']:.3f}, cell-rate error {err[-1]:.3f} "
              f"(part 4 runs found: {', '.join(found) or 'none'})", flush=True)
    return arrays, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stream", choices=["ten_digits", "one_digit", "both"], default="ten_digits")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--networks", nargs="+", choices=r4.NETWORKS, default=list(r4.NETWORKS),
                        help="networks to run (default: both)")
    parser.add_argument("--smoke", action="store_true", help="2 s and 64 test images, to check the pipeline")
    parser.add_argument("--rerun", action="store_true", help="simulate the slow-ADS runs again (overwrites them)")
    args = parser.parse_args()
    networks = [n for n in r4.NETWORKS if n in args.networks]
    preset = "long50_smoke" if args.smoke else "long50"
    streams = ["ten_digits", "one_digit"] if args.stream == "both" else [args.stream]
    threads = args.threads or max(1, (os.cpu_count() or 1) // max(args.workers, 1))
    out = r4.OUT / "smoke" if args.smoke else r4.OUT
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for stream in streams:
        cache = r4.OUT / "cache" / (f"{stream}_smoke" if args.smoke else stream)
        print(f"{stream}, preset {preset}, ADS k = {K_SCALING:g}: cache {cache}", flush=True)
        print("frozen runs (loaded if part 4 saved them; they set the ADS goals):", flush=True)
        rows = _run_jobs([(stream, preset, cache, n, "frozen", threads, False) for n in networks],
                         min(args.workers, len(networks)))
        print("slow-ADS runs:", flush=True)
        rows += _run_jobs([(stream, preset, cache, n, CONDITION, threads, args.rerun) for n in networks],
                          args.workers)
        arrays, meta = analyse(stream, preset, cache, networks)
        meta["runs"] = rows
        np.savez_compressed(out / f"slow_ads_{stream}.npz", **arrays)
        (out / f"slow_ads_{stream}.json").write_text(json.dumps(meta, indent=1, default=float))
        print(f"saved {out / ('slow_ads_' + stream)}.npz", flush=True)
    print(f"part 4b done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
