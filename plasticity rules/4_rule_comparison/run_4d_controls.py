"""Part 4d: van Rossum without his noise, for 50 s, with and without the slow ADS.

Van Rossum's rule adds multiplicative noise nu w to every update (his fit to the spread of Bi &
Poo's data); Gütig's rule has none, and calcium runs without its paper's noise (snnlab has none).
This part runs van Rossum's two final variants again without the noise, so the final figures
can show both versions side by side and the comparison with Gütig can use deterministic rules
throughout:

    vr_no_noise            van Rossum STDP, sigma = 0 (section 3's condition "vr_no_noise")
    vr_ads_slow_no_noise   van Rossum STDP + cell ADS at 10x (part 4b's "vr_cell_slow"), sigma = 0

Everything else is part 4's and 4b's: the same stream, test images, STDP parameters, ADS
parameters and goals (each cell's frozen rate), and the same cache. Section 3 ran the first one for
10 s: the noise changed neither the accuracy (PING -0.8 vs +0.2 pp, COBA -34.0 vs -33.8 pp) nor
the pull towards w* (rule_speed_matching.ipynb, section 11). This part checks the 50 s.

From the repository root:

    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_4d_controls.py" --smoke   # 2 s, checks the pipeline
    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_4d_controls.py"
    uv run python "plasticity rules/4_rule_comparison/run_final.py"    # then: the final figures with these runs

Runtime: four plastic runs (two variants x PING and COBA) of 500,000 steps at ~12-14 ms: about
2-2.5 h with --workers 4 (part 4b ran two side by side in ~2 h), plus 10 accuracy tests per run.
--variants and --networks run fewer. Saved runs load instead of being simulated again.

Output:
    data/4_rule_comparison/4_long/controls_<stream>.npz / .json   keys as part 4b's, prefixed <network>__<variant>__
    data/4_rule_comparison/4_long/weights/<stream>/<network>__<variant>.npz   w_0s, w_10s, w_50s
    the runs themselves in 4_long/cache/<stream>/<network>/<condition>.npz (a snapshot every 5 s)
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

# final-figure variant -> (condition in the cache, its spec; None = already in trained_networks.CONDITIONS)
CONTROLS = {
    "vr_no_noise": ("vr_no_noise", None),
    "vr_ads_slow_no_noise": (
        "vr_cell_slow_no_noise",
        dict(
            rule="vanrossum",
            noise=False,
            homeostasis="cell",
            settings=dict(k_scaling=10.0),  # ADS at 10x, as part 4b (the papers' ordering)
            label="van Rossum + cell homeostasis, ADS 10x, no noise",
        ),
    ),
}


def setup(stream, preset, cache):
    """Part 4's setup, plus these conditions (registered in every process)."""
    tn, exp = r4.setup(stream, preset, cache)
    for condition, spec in CONTROLS.values():
        if spec is not None:
            tn.CONDITIONS[condition] = spec
        elif condition not in tn.CONDITIONS:
            raise KeyError(f"trained_networks.CONDITIONS has no {condition!r}")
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
            print(f"  {r['network']:5s} {r['condition']:22s} {'loaded' if r['loaded'] else 'simulated'} "
                  f"in {r['minutes']:6.1f} min ({r['ms_per_step']:5.2f} ms/step when simulated), "
                  f"accuracy {r['accuracy_minutes']:4.1f} min", flush=True)
    return rows


def analyse(stream, preset, cache, variants, networks=r4.NETWORKS):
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
    meta = dict(stream=stream, preset=preset, cache=str(cache), points=points, duration_s=exp.duration_s,
                variants={v: dict(condition=CONTROLS[v][0], spec=dict(tn.CONDITIONS[CONTROLS[v][0]])) for v in variants},
                networks={})
    for net_name in networks:
        net = exp.nets[net_name]
        initial = net.w_in
        meta["networks"][net_name] = dict(label=net.label, conditions={})
        for variant in variants:
            condition = CONTROLS[variant][0]
            result, loaded, _ = tn.run_condition(exp, net_name, condition)
            pred = tn.accuracy_for(exp, net_name, condition, result)
            key = f"{net_name}__{variant}__"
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
            record = {"w_0s": initial.astype(np.float32)}
            for s, b in record_at.items():
                record[f"w_{s}s"] = np.asarray(result[f"w_snapshot_{b:03d}"], dtype=np.float32)
            np.savez_compressed(weights_dir / f"{net_name}__{variant}.npz", **record)
            params = tn.condition_params(exp, net_name, condition)
            meta["networks"][net_name]["conditions"][variant] = dict(
                condition=condition, loaded=bool(loaded), accuracy=acc, label=tn.CONDITIONS[condition]["label"],
                parameters=dict(vanrossum=params["vanrossum"], scaling=params["scaling"]))
            print(f"  {net.label:5s} {variant:22s}: accuracy " + " ".join(f"{a:.1f}" for a in acc)
                  + f" % | at the end: weight corr {stats[-1]['corr']:.3f}, moved {100 * stats[-1]['rel_abs_change']:.1f} %, "
                  f"E {arrays[key + 'block_E_rate_hz'][-1]:.1f} Hz", flush=True)
    return arrays, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stream", choices=["ten_digits", "one_digit", "both"], default="ten_digits")
    parser.add_argument("--variants", nargs="+", choices=list(CONTROLS), default=list(CONTROLS))
    parser.add_argument("--networks", nargs="+", choices=r4.NETWORKS, default=list(r4.NETWORKS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="2 s and 64 test images, to check the pipeline")
    parser.add_argument("--rerun", action="store_true", help="simulate these runs again (overwrites them)")
    args = parser.parse_args()
    networks = [n for n in r4.NETWORKS if n in args.networks]
    variants = [v for v in CONTROLS if v in args.variants]
    preset = "long50_smoke" if args.smoke else "long50"
    streams = ["ten_digits", "one_digit"] if args.stream == "both" else [args.stream]
    threads = args.threads or max(1, (os.cpu_count() or 1) // max(args.workers, 1))
    out = r4.OUT / "smoke" if args.smoke else r4.OUT
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for stream in streams:
        cache = r4.OUT / "cache" / (f"{stream}_smoke" if args.smoke else stream)
        print(f"{stream}, preset {preset}, variants {', '.join(variants)}: cache {cache}", flush=True)
        print("frozen runs (loaded if part 4 saved them; they set the ADS goals):", flush=True)
        rows = _run_jobs([(stream, preset, cache, n, "frozen", threads, False) for n in networks],
                         min(args.workers, len(networks)))
        jobs = [(stream, preset, cache, n, CONTROLS[v][0], threads, args.rerun) for n in networks for v in variants]
        print(f"runs without noise ({len(jobs)}), {args.workers} at a time:", flush=True)
        rows += _run_jobs(jobs, args.workers)
        arrays, meta = analyse(stream, preset, cache, variants, networks)
        meta["runs"] = rows
        np.savez_compressed(out / f"controls_{stream}.npz", **arrays)
        (out / f"controls_{stream}.json").write_text(json.dumps(meta, indent=1, default=float))
        print(f"saved {out / ('controls_' + stream)}.npz. Next: run_final.py, then final_figures.ipynb.", flush=True)
    print(f"part 4d done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
