"""Part 4: 50 s of plasticity in PING and COBA: forgetting over a longer stream.

Part 3, five times longer. The same trained networks, rules, parameters and
speed-ups (common/trained_networks.py), the same five variants:

    frozen | van Rossum: STDP (vr) | van Rossum: STDP + ADS (vr_cell) | Gütig | calcium

What changes:
- 50 s of plasticity: 250 presentations of 200 ms, without reset.
  ten_digits (default): 250 different images, 25 of each digit. The first 50 are
  Part 3's stream, in Part 3's order, so 0-10 s repeat Part 3; the other 200 are
  new images in a seeded random order. No image is shown twice; none is a test image.
  one_digit: one image of a 2, 250 times (Part 3's one-digit stream, extended).
- Test accuracy every 5 s (0, 5, ..., 50 s): frozen copies of the weights on the
  same 500 test images with the same Poisson spikes (exp002's protocol).
- Weight distributions every 5 s (the notebook shows 0, 10 and 50 s); rate and
  rhythm in 1-s blocks.
- A record of the changed X->E weights at 10 s and 50 s, for later experiments:
      plasticity rules/data/4_rule_comparison/4_long/weights/<stream>/<network>__<variant>.npz
  keys w_0s (trained), w_10s, w_50s: float32 [784 inputs, 1024 E cells] in uS,
  snnlab's runtime layout of input_to_E.weight (source x target). To test them:
      import numpy as np, trained_networks as tn
      w = np.load(path)["w_50s"]
      pixels, labels = tn.load_mnist()
      _, test_x, test_y = tn.test_set(pixels, labels, 500)
      net = tn.load_network("ping", scratch)
      accuracy = (tn.accuracy(net, w, test_x, test_y, scratch) == test_y).mean()
  The full runs (a snapshot every 5 s, every spike) stay in the cache:
      4_long/cache/<stream>/<network>/<condition>.npz  (w_snapshot_000 ... w_snapshot_250)

From the repository root:

    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_4_long.py" --smoke   # 2 s, checks the pipeline
    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_4_long.py"

Runtime: a plastic run is 500,000 steps at 7-15 ms (Part 3's timings), so
1-2 h each; the 8 plastic runs with --workers 4 take about 3-5 h, plus 10
accuracy tests per run (a few minutes each). Saved runs load instead of being
simulated again; an interrupted run restarts only the unfinished conditions.
--stream one_digit | both adds the one-digit stream (another 3-5 h).
--networks ping runs (or only analyses) PING: saved COBA runs are ignored, missing
ones are not simulated. Running without it later adds COBA and loads PING.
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
FOLDER = HERE.parent
sys.path.insert(0, str(FOLDER / "common"))

OUT = FOLDER / "data" / "4_rule_comparison" / "4_long"
NETWORKS = ("ping", "coba")
VARIANTS = {"frozen": "frozen", "vr": "vr", "vr_ads": "vr_cell", "gutig": "gutig", "calcium": "calcium"}
SIZES = {"E": 1024, "I": 256}
SECONDS = 50
PRESENTATIONS = SECONDS * 5  # 200-ms presentations
PART3_PER_CLASS = 5  # Part 3's ten-digit stream: 5 images of every digit
PRESETS = {
    "long50": dict(
        presentations=PRESENTATIONS,
        accuracy_images=500,
        accuracy_at={f"{s} s": 5 * s for s in range(5, SECONDS + 1, 5)},
        snapshots=tuple(range(0, PRESENTATIONS + 1, 25)),  # every 5 s
        block_presentations=5,
    ),
    "long50_smoke": dict(
        presentations=10,
        accuracy_images=64,
        accuracy_at={"1 s": 5, "2 s": 10},
        snapshots=(0, 5, 10),
        block_presentations=5,
    ),
}
RECORD_S = {"long50": (10, 50), "long50_smoke": (1, 2)}  # seconds at which the weights are saved
OPTIONS = {"one_digit": dict(digit=2, same_image=True), "ten_digits": dict(per_class=PART3_PER_CLASS)}
LIN_EDGES = np.linspace(0.0, 0.45, 181)


def extended_plan(tn, labels, presentations):
    """Part 3's 50 presentations, then new images: 25 per digit in all, none repeated."""
    first = tn.balanced_stream(labels, PART3_PER_CLASS)
    used = {item["image"] for item in first}
    more = [item for item in tn.balanced_stream(labels, presentations // 10) if item["image"] not in used]
    plan = (first + more)[:presentations]
    if len({item["image"] for item in plan}) != len(plan):
        raise ValueError("an image repeats in the stream")
    return plan


def setup(stream, preset, cache):
    """trained_networks.setup with this part's presets and, for ten_digits, the extended stream.

    Every process calls this, so every process sees the same plan.
    """
    import trained_networks as tn

    tn.PRESETS.update(PRESETS)
    exp = tn.setup(stream, preset, NETWORKS, **OPTIONS[stream], out=cache)
    if stream == "ten_digits":
        exp.plan = extended_plan(tn, exp.labels, exp.settings["presentations"])
        if set(exp.test_ids.tolist()) & {item["image"] for item in exp.plan}:
            raise ValueError("stream images overlap the test images")
        exp.duration_s = len(exp.plan) * exp.nets[NETWORKS[0]].proto["presentation_ms"] / 1000
    return tn, exp


def _work(job):
    """One condition of one network in a fresh process: simulate (or load), then accuracy."""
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
            print(f"  {r['network']:5s} {r['condition']:8s} {'loaded' if r['loaded'] else 'simulated'} "
                  f"in {r['minutes']:6.1f} min ({r['ms_per_step']:5.2f} ms/step when simulated), "
                  f"accuracy {r['accuracy_minutes']:4.1f} min", flush=True)
    return rows


def weight_stats(current, initial, edges_log):
    """Distribution of the existing synapses (trained weight > 0) and how far they moved."""
    present = initial > 0
    w, w0 = current[present].astype(np.float64), initial[present].astype(np.float64)
    return dict(
        hist_log=np.histogram(w[w > 0], bins=edges_log)[0],
        hist_lin=np.histogram(w, bins=LIN_EDGES)[0],
        mean=float(w.mean()),
        sd=float(w.std()),
        median=float(np.median(w)),
        p99=float(np.percentile(w, 99)),
        corr=float(np.corrcoef(w, w0)[0, 1]) if np.std(w) > 0 else 1.0,
        rel_abs_change=float(np.abs(w - w0).mean() / w0.mean()),
    )


def analyse(stream, preset, cache, networks=NETWORKS):
    """Accuracy, activity and weights of every network and variant; saves the weight record."""
    import measures as ms

    tn, exp = setup(stream, preset, cache)
    points = exp.points  # {"trained": 0, "5 s": 25, ...}
    snaps = list(exp.settings["snapshots"])
    pres_s = exp.nets[NETWORKS[0]].proto["presentation_ms"] / 1000
    record_at = {s: int(round(s / pres_s)) for s in RECORD_S[preset]}
    if not set(record_at.values()) <= set(snaps):
        raise ValueError("the weight record needs a snapshot at every recorded second")
    weights_dir = OUT / "weights" / (f"{stream}_smoke" if preset.endswith("smoke") else stream)
    weights_dir.mkdir(parents=True, exist_ok=True)
    arrays = dict(
        acc_t_s=np.array([b * pres_s for b in points.values()]),
        snap_t_s=np.array(snaps) * pres_s,
        weight_edges_log=tn.HIST_EDGES,
        weight_edges_lin=LIN_EDGES,
    )
    meta = dict(stream=stream, preset=preset, cache=str(cache), points=points, variants=VARIANTS,
                record_s=list(record_at), duration_s=exp.duration_s, test_images=int(len(exp.test_y)),
                plan_labels=[int(item["label"]) for item in exp.plan],
                plan_images=[int(item["image"]) for item in exp.plan],
                networks={}, weight_records={})
    for net_name in networks:
        net = exp.nets[net_name]
        initial = net.w_in
        meta["networks"][net_name] = dict(label=net.label, conditions={}, parameters=exp.params[net_name])
        for variant, condition in VARIANTS.items():
            result, loaded, _ = tn.run_condition(exp, net_name, condition)
            pred = tn.accuracy_for(exp, net_name, condition, result)
            key = f"{net_name}__{variant}__"
            # accuracy every 5 s, overall and per digit
            acc = [100.0 * float(np.mean(pred[p] == exp.test_y)) for p in points]
            arrays[key + "acc"] = np.array(acc)
            arrays[key + "acc_per_digit"] = np.array(
                [[100.0 * float(np.mean(pred[p][exp.test_y == d] == d)) for d in range(10)] for p in points])
            # activity: rate per presentation; rate and rhythm per 1-s block
            for pop, r in ms.presentation_rates(result, SIZES).items():
                arrays[key + f"rate_{pop}"] = np.asarray(r, dtype=float)
            m = ms.stream_measures(result, SIZES, block_presentations=exp.settings["block_presentations"])
            for pop in net.pops:
                for k in ("rate_hz", "rhythm_contrast", "spectral_peak_hz", "isi_cv_mean"):
                    arrays[key + f"block_{pop}_{k}"] = np.asarray(m[pop][k], dtype=float)
            # weights at every 5-s snapshot (frozen: always the trained weights)
            stats = []
            for b in snaps:
                snap = f"w_snapshot_{b:03d}"
                current = result[snap].astype(np.float64) if snap in result else initial
                stats.append(weight_stats(current, initial, tn.HIST_EDGES))
            for k in stats[0]:
                arrays[key + f"w_{k}"] = np.array([s[k] for s in stats])
            # after every presentation (plastic runs only)
            for k in ("w_mean_existing", "w_std_existing", "w_rel_abs_change", "w_rel_net_change", "w_correlation"):
                if k in result:
                    arrays[key + k + "_per_presentation"] = np.asarray(result[k], dtype=float)
            # the record of the changed weights
            if variant != "frozen":
                record = {"w_0s": initial.astype(np.float32)}
                for s, b in record_at.items():
                    record[f"w_{s}s"] = np.asarray(result[f"w_snapshot_{b:03d}"], dtype=np.float32)
                path = weights_dir / f"{net_name}__{variant}.npz"
                np.savez_compressed(path, **record)
                meta["weight_records"][f"{net_name}__{variant}"] = dict(
                    path=str(path.relative_to(FOLDER)), keys=list(record), condition=condition)
            meta["networks"][net_name]["conditions"][variant] = dict(
                condition=condition, loaded=bool(loaded), accuracy=acc, label=tn.CONDITIONS[condition]["label"])
            print(f"  {net.label:5s} {variant:8s}: accuracy " + " ".join(f"{a:.1f}" for a in acc)
                  + f" % | at the end: weight corr {stats[-1]['corr']:.3f}, "
                  f"mean {stats[-1]['mean']:.4f} uS, E {arrays[key + 'block_E_rate_hz'][-1]:.1f} Hz", flush=True)
    (weights_dir / "README.txt").write_text(
        "Changed X->E weights of run_4_long.py (stream " + stream + ").\n"
        "One file per network and variant: <network>__<variant>.npz, variant in vr, vr_ads (STDP + ADS), "
        "gutig, calcium.\n"
        "Keys: w_0s (trained), " + ", ".join(f"w_{s}s" for s in record_at) + " (after that many seconds of "
        "plasticity).\nEach is float32 [784 inputs, 1024 E cells] in uS: snnlab's runtime layout of "
        "input_to_E.weight (source x target).\n"
        "Rules and settings: common/trained_networks.CONDITIONS and the parameters in ../" + stream + ".json.\n")
    return arrays, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stream", choices=["ten_digits", "one_digit", "both"], default="ten_digits")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--networks", nargs="+", choices=NETWORKS, default=list(NETWORKS),
                        help="networks to run and analyse (default: both)")
    parser.add_argument("--smoke", action="store_true", help="2 s and 64 test images, to check the pipeline")
    parser.add_argument("--rerun", action="store_true",
                        help="simulate again even if a run with these settings is saved (overwrites it)")
    args = parser.parse_args()
    networks = [n for n in NETWORKS if n in args.networks]
    preset = "long50_smoke" if args.smoke else "long50"
    streams = ["ten_digits", "one_digit"] if args.stream == "both" else [args.stream]
    threads = args.threads or max(1, (os.cpu_count() or 1) // args.workers)
    out = OUT / "smoke" if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for stream in streams:
        cache = OUT / "cache" / (f"{stream}_smoke" if args.smoke else stream)
        print(f"{stream}, preset {preset}, {threads} threads per worker: cache {cache}", flush=True)
        print("frozen runs (the ADS goals) and the trained accuracy:", flush=True)
        rows = _run_jobs([(stream, preset, cache, n, "frozen", threads, args.rerun) for n in networks],
                         min(args.workers, len(networks)))
        plastic = [c for c in VARIANTS.values() if c != "frozen"]
        print(f"plastic runs ({len(plastic) * len(networks)}), {args.workers} at a time:", flush=True)
        rows += _run_jobs([(stream, preset, cache, n, c, threads, args.rerun) for n in networks for c in plastic],
                          args.workers)
        print("accuracy table, activity, weights and the weight record:", flush=True)
        arrays, meta = analyse(stream, preset, cache, networks)
        meta["runs"] = rows
        np.savez_compressed(out / f"{stream}.npz", **arrays)
        (out / f"{stream}.json").write_text(json.dumps(meta, indent=1, default=float))
        print(f"saved {out / stream}.npz and the weights in {OUT / 'weights'}", flush=True)
    print(f"part 4 done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
