"""Part 5: the four rules from random X->E weights, 10 or 20 s of MNIST, PING and COBA.

Parts 3-4 start from trained weights and measure forgetting. Here the X->E weights
start with no structure, and the question is the reverse: does unsupervised
plasticity make the E layer any better at telling digits apart?

The random start (--init), one matrix per network, seed 5000:
  uniform (default)  every weight drawn uniformly from [0, high], on a random subset
                     of synapses as large as the trained network's (PING 68 %, COBA
                     18 %). high is calibrated once, before the runs, so that the
                     random frozen network fires at the trained network's mean E rate
                     on 100 images; high never exceeds the largest trained weight (the
                     bounds of the trained weights). Without this calibration a
                     uniform start is either silent or saturated, and no rule can act.
  uniform_full       uniform on [0, largest trained weight] at every synapse: the full
                     bounds, uncalibrated. Its mean input drive is ~5x (PING) to ~20x
                     (COBA) the trained one, so expect saturated firing.
  shuffle            each cell's trained weights shuffled over the inputs and rescaled
                     to its trained mean drive (the first version of this part).
The rules, their parameters and speed-ups are parts 3-4's (from the trained weights);
ADS goals are the random network's own frozen rates. The stream is 5 images of every
digit per 10 s (part 3's for 10 s), none repeated.

Three accuracies on part 3's 500 test images, every 2 s, from frozen copies of the
weights. They differ in how much the readout itself is fitted:
  readout     the network's own trained E->readout weights. They belong to the
              trained receptive fields, so a random start sits at chance (10 %);
              unsupervised plasticity cannot restore them.
  assignment  Diehl & Cook (2015), the usual score for unsupervised STDP on MNIST:
              each E cell is labelled with the digit it fires most for on 1000 other
              images; a test image gets the digit whose cells fire most, on average.
              Nothing is fitted but one label per cell, so it rises only if cells
              become digit-selective.
  probe       a linear classifier (ridge regression) fitted on the E spike counts of
              the 1000 other images. A linear classifier on the raw pixels already
              reaches ~90 % on MNIST, and random projections keep most of that, so the
              probe is high even for a random network. It measures how much digit
              information the E layer passes on, not what the network has learned.

From the repository root:

    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_5_random_init.py" --smoke
    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_5_random_init.py"
    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_5_random_init.py" --seconds 20
    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_5_random_init.py" --networks ping

Runtime (10 s): ~5-10 min of calibration, 8 plastic runs of 100,000 steps (~20-30 min
each) and 6 frozen tests of 1500 images per plastic run (~3-5 min each), 4 at a time:
about 2 h (PING only ~1 h). 20 s: about twice as long. Saved runs and tests load
instead of running again.

Output: data/4_rule_comparison/5_random/ten_digits_<init>_<seconds>s.npz / .json;
cache in 5_random/cache/<init>_<seconds>s/.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent
sys.path.insert(0, str(FOLDER / "common"))

OUT = FOLDER / "data" / "4_rule_comparison" / "5_random"
NETWORKS = ("ping", "coba")
VARIANTS = {"frozen": "frozen", "vr": "vr", "vr_ads": "vr_cell", "gutig": "gutig", "calcium": "calcium"}
INITS = ("uniform", "uniform_full", "shuffle")
SIZES = {"E": 1024, "I": 256}
SEED = 5000
STREAM = "ten_digits"
LAMBDAS = (0.1, 1.0, 10.0, 100.0, 1000.0)  # ridge penalties tried on a held-out fifth
CALIBRATION_IMAGES = 100  # 10 per digit, for the uniform start's scale
CALIBRATION_STEPS = 8  # bisection steps on log(high)


def preset_name(seconds, smoke):
    return f"random{seconds}_smoke" if smoke else f"random{seconds}"


def make_preset(seconds, smoke):
    """trained_networks preset: 5 presentations per second, a snapshot every 2 s."""
    if smoke:
        return dict(presentations=4, accuracy_images=40, accuracy_at={}, snapshots=(0, 2, 4), block_presentations=2)
    n = 5 * seconds
    return dict(presentations=n, accuracy_images=500, accuracy_at={}, snapshots=tuple(range(0, n + 1, 10)),
                block_presentations=5)


def probe_train_size(smoke):
    return 60 if smoke else 1000


def shuffled_weights(w_trained, rates_hz, seed):
    """Shuffle each cell's weights over inputs, rescale to its trained mean drive, cap."""
    rng = np.random.default_rng(seed)
    w = rng.permuted(w_trained, axis=0)  # every column (E cell) shuffled on its own
    drive0, drive = rates_hz @ w_trained, rates_hz @ w
    scale = np.where(drive > 0, drive0 / np.maximum(drive, 1e-12), 1.0)
    cap = float(w_trained.max())
    scaled = w * scale[None, :]
    info = dict(kind="shuffle", scale_median=float(np.median(scale)),
                capped_fraction=float((scaled[w > 0] > cap).mean()))
    return np.minimum(scaled, cap), info


def uniform_base(shape, existing_fraction, seed):
    """Uniform [0, 1) weights on a random subset of synapses (the rest zero)."""
    rng = np.random.default_rng(seed)
    exist = rng.random(shape) < existing_fraction
    return np.where(exist, rng.random(shape), 0.0)


def calibration_path(cache):
    return Path(cache) / "uniform_calibration.json"


def start_weights(init, k, net, rates_hz, cache):
    """The random X->E matrix of network k and a description of it."""
    w_trained = net.w_in
    cap = float(w_trained.max())
    if init == "shuffle":
        w, info = shuffled_weights(w_trained, rates_hz, SEED + k)
    elif init == "uniform_full":
        w = uniform_base(w_trained.shape, 1.0, SEED + k) * cap
        info = dict(kind="uniform_full", high=cap, existing_fraction=1.0)
    else:
        cal = json.loads(calibration_path(cache).read_text())[net.name]
        w = uniform_base(w_trained.shape, cal["existing_fraction"], SEED + k) * cal["high"]
        info = dict(kind="uniform", **cal)
    info["drive_ratio"] = float((rates_hz @ w).mean() / (rates_hz @ w_trained).mean())
    info["corr_with_trained"] = float(np.corrcoef(w.ravel(), w_trained.ravel())[0, 1])
    return w, info


def base_setup(preset, cache):
    import trained_networks as tn

    seconds_preset = PRESETS_CACHE[preset]
    tn.PRESETS[preset] = seconds_preset
    per_class = max(1, math.ceil(seconds_preset["presentations"] / 10))
    exp = tn.setup(STREAM, preset, NETWORKS, per_class=per_class, out=cache)  # params from the trained weights
    return tn, exp


def setup(preset, cache, init):
    """Part 3's networks with the random X->E weights in place (the rules keep trained-weight parameters)."""
    import torch

    tn, exp = base_setup(preset, cache)
    trained = dict(exp.nets)
    infos = {}
    for k, name in enumerate(NETWORKS):
        net = trained[name]
        w, infos[name] = start_weights(init, k, net, exp.rates, cache)
        parameters = dict(net.parameters)
        parameters[tn.KEY] = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
        digest = hashlib.sha256(parameters[tn.KEY].numpy().tobytes()).hexdigest()
        spec = dict(net.spec, checkpoint_sha256=f"{net.spec['checkpoint_sha256']}+{init}:{digest[:16]}")
        path = tn.write_checkpoint(net.bundle, parameters, Path(cache) / "scratch" / f"{name}_{init}.pth")
        exp.nets[name] = dataclasses.replace(net, parameters=parameters, checkpoint=path, spec=spec)
    return tn, exp, trained, infos


def probe_images(tn, exp, n_train):
    """Balanced images for fitting the readouts: pool images not in the stream or the test set."""
    used = {item["image"] for item in exp.plan} | set(exp.test_ids.tolist())
    per_digit = n_train // 10
    pool = tn.stream_pool(len(exp.labels))
    chosen = []
    for d in range(10):
        chosen += [int(i) for i in pool if exp.labels[i] == d and i not in used][:per_digit]
    return np.array(chosen)


def counts_and_readout(tn, net, w_in, images, scratch, tag, batch_size=64):
    """E spike counts per image and the readout's prediction (frozen weights, exp002's spikes)."""
    import torch
    from snnlab import sim

    parameters = dict(net.parameters)
    parameters[tn.KEY] = torch.from_numpy(np.ascontiguousarray(w_in, dtype=np.float32))
    path = tn.write_checkpoint(net.bundle, parameters, Path(scratch) / f"{net.name}_{tag}_probe.pth")
    performance = sim.Performance(**tn.PERFORMANCE)
    generator = torch.Generator().manual_seed(tn.ACCURACY_ENCODER_SEED)
    n_e = net.proto["n_e"]
    counts, preds = [], []
    for start in range(0, len(images), batch_size):
        batch = images[start: start + batch_size]
        drive = sim.encode_images_poisson(torch.from_numpy(batch), net.proto["steps"], net.proto["dt_ms"],
                                          net.proto["input_rate_hz"], generator=generator)
        with torch.inference_mode():
            result = sim.simulate(bundle=net.bundle, checkpoint=path,
                                  input_bindings=[sim.DenseArrayBinding("drive", drive)], seed=tn.SEED,
                                  device="cpu", performance=performance, diagnostics=False,
                                  retain_parameters=False, retain_final_state=False, retain_runtime_state=False)
        c = result.outputs["E_count"].cpu().numpy()
        if c.size != len(batch) * n_e:
            raise ValueError(f"E_count has shape {c.shape}, expected ({len(batch)}, {n_e})")
        counts.append(c.reshape(len(batch), n_e).astype(np.float32))
        preds.append(result.outputs["class_scores"].cpu().numpy().reshape(len(batch), -1).argmax(axis=1))
    return np.concatenate(counts), np.concatenate(preds)


def calibrate_uniform(preset, cache, rerun=False):
    """Pick each network's uniform upper bound so the random frozen network fires at the trained E rate."""
    path = calibration_path(cache)
    if path.exists() and not rerun:
        return json.loads(path.read_text())
    tn, exp = base_setup(preset, cache)
    ids = probe_images(tn, exp, CALIBRATION_IMAGES)
    images = exp.pixels[ids]
    scratch = Path(cache) / "scratch" / "calibration"
    scratch.mkdir(parents=True, exist_ok=True)
    out = {}
    for k, name in enumerate(NETWORKS):
        net = exp.nets[name]
        pres_s = net.proto["presentation_ms"] / 1000
        cap = float(net.w_in.max())
        p = float((net.w_in > 0).mean())
        base = uniform_base(net.w_in.shape, p, SEED + k)

        def rate(w, tag, net=net, pres_s=pres_s):
            return float(counts_and_readout(tn, net, w, images, scratch, tag)[0].mean() / pres_s)

        target = rate(net.w_in, "trained")
        lo, hi = cap / 256, cap  # bisection on log(high), within the trained weights' bounds
        tried = {cap: rate(base * cap, "cal")}
        if tried[cap] <= target:
            high = cap  # even the largest trained weight cannot reach the target: stay at the bound
        else:
            for _ in range(CALIBRATION_STEPS):
                mid = math.sqrt(lo * hi)
                tried[mid] = rate(base * mid, "cal")
                lo, hi = (mid, hi) if tried[mid] < target else (lo, mid)
            high = math.sqrt(lo * hi)
            tried[high] = rate(base * high, "cal")
        out[name] = dict(high=high, existing_fraction=p, cap=cap, target_rate_hz=target, rate_hz=tried[high],
                         images=CALIBRATION_IMAGES)
        print(f"  {net.label:5s} uniform start: high {high:.4f} uS (largest trained weight {cap:.4f}), "
              f"{100 * p:.0f} % of synapses, E {tried[high]:.1f} Hz (trained {target:.1f} Hz)", flush=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def ridge_probe(x_train, y_train, x_test, seed=0):
    """One-vs-all ridge regression on standardised counts; the penalty is picked on a held-out fifth."""
    mu, sd = x_train.mean(axis=0), x_train.std(axis=0)
    sd[sd == 0] = 1.0
    a, b = (x_train - mu) / sd, (x_test - mu) / sd
    a = np.hstack([a, np.ones((len(a), 1))])
    b = np.hstack([b, np.ones((len(b), 1))])
    t = np.eye(10)[y_train]

    def fit(xa, ta, lam):
        reg = lam * np.eye(xa.shape[1])
        reg[-1, -1] = 0.0  # no penalty on the bias
        return np.linalg.solve(xa.T @ xa + reg, xa.T @ ta)

    order = np.random.default_rng(seed).permutation(len(a))
    hold, keep = order[: len(a) // 5], order[len(a) // 5:]
    scores = {lam: float(np.mean((a[hold] @ fit(a[keep], t[keep], lam)).argmax(1) == y_train[hold]))
              for lam in LAMBDAS}
    best = max(scores, key=scores.get)
    return (b @ fit(a, t, best)).argmax(axis=1), best


def assignment_readout(c_fit, y_fit, c_test):
    """Diehl & Cook (2015): label each cell with its strongest digit, vote with the labelled cells' mean."""
    means = np.stack([c_fit[y_fit == d].mean(axis=0) for d in range(10)])  # [digit, cell]
    label = means.argmax(axis=0)
    responsive = means.max(axis=0) > 0  # a cell silent on every fit image gets no label
    scores = np.full((len(c_test), 10), -1.0)
    for d in range(10):
        cells = responsive & (label == d)
        if cells.any():
            scores[:, d] = c_test[:, cells].mean(axis=1)
    return scores.argmax(axis=1), int(responsive.sum())


def evaluate(tn, net, w, exp, probe_ids, scratch, cache_dir, tag, rerun):
    """Readout, assignment and probe accuracy of one set of frozen weights (cached)."""
    x_fit, y_fit = exp.pixels[probe_ids], exp.labels[probe_ids]
    digest = hashlib.sha256(np.ascontiguousarray(w, dtype=np.float32).tobytes()).hexdigest()
    key = tn.settings_key("probe/v2", net.name, digest, probe_ids.tolist(), exp.test_ids.tolist(), LAMBDAS)

    def compute():
        c_fit, _ = counts_and_readout(tn, net, w, x_fit, scratch, tag + "_fit")
        c_test, readout = counts_and_readout(tn, net, w, exp.test_x, scratch, tag + "_test")
        probe, lam = ridge_probe(c_fit, y_fit, c_test)
        assign, labelled = assignment_readout(c_fit, y_fit, c_test)
        return dict(probe=probe, readout=readout, assign=assign, lam=np.array(lam), labelled=np.array(labelled),
                    test_counts=c_test.astype(np.int16), fit_counts=c_fit.astype(np.int16))

    result, _ = tn.cached(Path(cache_dir) / f"{tag}.npz", key, compute, rerun=rerun)
    return result


def _work(job):
    """One condition of one network: simulate (or load), then test every snapshot."""
    preset, cache, init, network, condition, threads, rerun = job
    import torch

    torch.set_num_threads(threads)
    tick = time.perf_counter()
    tn, exp, trained, _ = setup(preset, cache, init)
    result, loaded, seconds = tn.run_condition(exp, network, condition, rerun=rerun)
    net = exp.nets[network]
    probe_ids = probe_images(tn, exp, probe_train_size(preset.endswith("smoke")))
    scratch = Path(cache) / "scratch" / f"{network}_{condition}"
    scratch.mkdir(parents=True, exist_ok=True)
    folder = Path(cache) / network / "probe"
    snaps = exp.settings["snapshots"]
    done = []
    if condition == "frozen":  # the random start, and the trained network for reference
        evaluate(tn, net, net.w_in, exp, probe_ids, scratch, folder, "frozen_000", rerun)
        evaluate(tn, trained[network], trained[network].w_in, exp, probe_ids, scratch, folder, "trained", rerun)
        done = [0]
    else:
        for b in snaps[1:]:  # boundary 0 is the frozen random start
            evaluate(tn, net, result[f"w_snapshot_{b:03d}"], exp, probe_ids, scratch, folder,
                     f"{condition}_{b:03d}", rerun)
            done.append(b)
    return dict(network=network, condition=condition, loaded=loaded, sim_minutes=seconds / 60,
                minutes=(time.perf_counter() - tick) / 60, snapshots=done,
                ms_per_step=float(result["ms_per_step"]))


def analyse(preset, cache, init, networks):
    """Accuracies, weights and rates from the saved runs and tests."""
    import measures as ms

    tn, exp, trained, infos = setup(preset, cache, init)
    snaps = list(exp.settings["snapshots"])
    pres_s = exp.nets[networks[0]].proto["presentation_ms"] / 1000
    arrays = dict(t_s=np.array(snaps) * pres_s, weight_edges_log=tn.HIST_EDGES)
    meta = dict(stream=STREAM, preset=preset, init=init, seed=SEED, snapshots=snaps, networks={},
                test_images=int(len(exp.test_y)), probe_train=probe_train_size(preset.endswith("smoke")),
                stream_images=len(exp.plan))
    y = exp.test_y
    measures = ("probe", "assign", "readout")
    for name in networks:
        net, w_trained = exp.nets[name], trained[name].w_in
        w_start = net.w_in
        folder = Path(cache) / name / "probe"
        info = dict(label=net.label, random_start=infos[name], conditions={})
        with np.load(folder / "trained.npz") as d:
            for m in measures:
                info[f"trained_{m}"] = 100.0 * float(np.mean(d[m] == y))
                arrays[f"{name}__trained__{m}"] = np.array(info[f"trained_{m}"])
        for label, w in (("trained", w_trained), ("start", w_start)):
            present = w > 0
            arrays[f"{name}__{label}__w_hist_log"] = np.histogram(w[present], bins=tn.HIST_EDGES)[0]
            arrays[f"{name}__{label}__w_mean"] = np.array(w[present].mean())
            arrays[f"{name}__{label}__w_sd"] = np.array(w[present].std())
        for variant, condition in VARIANTS.items():
            result, _, _ = tn.run_condition(exp, name, condition)
            key = f"{name}__{variant}__"
            acc = {m: [] for m in measures}
            hist, mean, sd, corr_trained, corr_start, labelled = [], [], [], [], [], []
            for b in snaps:
                tag = "frozen_000" if (variant == "frozen" or b == 0) else f"{condition}_{b:03d}"
                with np.load(folder / f"{tag}.npz") as d:
                    for m in measures:
                        acc[m].append(100.0 * float(np.mean(d[m] == y)))
                    labelled.append(int(d["labelled"]))
                snap = f"w_snapshot_{b:03d}"
                w = result[snap].astype(np.float64) if snap in result else w_start
                exist = w_start > 0  # the random start's synapses (zeros stay zero)
                hist.append(np.histogram(w[exist & (w > 0)], bins=tn.HIST_EDGES)[0])
                mean.append(float(w[exist].mean()))
                sd.append(float(w[exist].std()))
                corr_trained.append(float(np.corrcoef(w.ravel(), w_trained.ravel())[0, 1]))
                corr_start.append(float(np.corrcoef(w[exist], w_start[exist])[0, 1]))
            for m in measures:
                arrays[key + m] = np.array(acc[m])
            arrays.update({key + "labelled_cells": np.array(labelled), key + "w_hist_log": np.array(hist),
                           key + "w_mean": np.array(mean), key + "w_sd": np.array(sd),
                           key + "w_corr_trained": np.array(corr_trained), key + "w_corr_start": np.array(corr_start)})
            for pop, r in ms.presentation_rates(result, SIZES).items():
                blocks = len(r) // exp.settings["block_presentations"]
                arrays[key + f"rate_{pop}"] = r[: blocks * exp.settings["block_presentations"]].reshape(
                    blocks, -1).mean(axis=1)
            info["conditions"][variant] = dict(condition=condition, **acc)
            print(f"  {net.label:5s} {variant:8s}: assignment " + " ".join(f"{p:5.1f}" for p in acc["assign"])
                  + " | probe " + " ".join(f"{p:5.1f}" for p in acc["probe"])
                  + f" | readout {acc['readout'][-1]:5.1f} | E {arrays[key + 'rate_E'].mean():.1f} Hz", flush=True)
        start = infos[name]
        print(f"  {net.label:5s} trained : assignment {info['trained_assign']:.1f}, "
              f"probe {info['trained_probe']:.1f}, readout {info['trained_readout']:.1f} | "
              f"start ({start['kind']}): input drive x{start['drive_ratio']:.2f} of trained, "
              f"corr with trained {start['corr_with_trained']:+.3f}", flush=True)
        meta["networks"][name] = info
    return arrays, meta


PRESETS_CACHE = {}  # filled in main and in every worker (via the job's preset name)


def _register(preset):
    seconds = int(preset.removeprefix("random").removesuffix("_smoke"))
    PRESETS_CACHE[preset] = make_preset(seconds, preset.endswith("_smoke"))


def _work_registered(job):
    _register(job[0])
    return _work(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--init", choices=INITS, default="uniform", help="the random start (see the docstring)")
    parser.add_argument("--seconds", type=int, choices=(10, 20), default=10, help="plasticity time")
    parser.add_argument("--networks", nargs="+", choices=NETWORKS, default=list(NETWORKS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="4 presentations and small test sets")
    parser.add_argument("--rerun", action="store_true", help="calibrate, simulate and test again even if saved")
    args = parser.parse_args()
    networks = [n for n in NETWORKS if n in args.networks]
    preset = preset_name(args.seconds, args.smoke)
    _register(preset)
    tag = f"{args.init}_{args.seconds}s"
    cache = OUT / "cache" / (f"{tag}_smoke" if args.smoke else tag)
    out = OUT / "smoke" if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    threads = args.threads or max(1, (os.cpu_count() or 1) // args.workers)
    started = time.perf_counter()
    print(f"random start '{args.init}', {args.seconds} s, preset {preset}, {threads} threads per worker: "
          f"cache {cache}", flush=True)
    if args.init == "uniform":
        print("calibrating the uniform start (each network's upper bound for the trained E rate):", flush=True)
        calibrate_uniform(preset, cache, rerun=args.rerun)
    jobs_frozen = [(preset, cache, args.init, n, "frozen", threads, args.rerun) for n in networks]
    print("frozen random networks (ADS goals) and the tests of the start and the trained networks:", flush=True)
    rows = _run_jobs_registered(jobs_frozen, min(args.workers, len(networks)))
    plastic = [c for c in VARIANTS.values() if c != "frozen"]
    print(f"plastic runs ({len(plastic) * len(networks)}), {args.workers} at a time:", flush=True)
    rows += _run_jobs_registered([(preset, cache, args.init, n, c, threads, args.rerun)
                                  for n in networks for c in plastic], args.workers)
    arrays, meta = analyse(preset, cache, args.init, networks)
    meta["runs"] = rows
    name = f"{STREAM}_{tag}"
    np.savez_compressed(out / f"{name}.npz", **arrays)
    (out / f"{name}.json").write_text(json.dumps(meta, indent=1, default=float))
    print(f"saved {out / name}.npz; part 5 done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


def _run_jobs_registered(jobs, workers):
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for f in as_completed([pool.submit(_work_registered, j) for j in jobs]):
            r = f.result()
            rows.append(r)
            how = "loaded" if r["loaded"] else f"simulated in {r['sim_minutes']:.1f} min"
            print(f"  {r['network']:5s} {r['condition']:8s} {how}; tests at {r['snapshots']} "
                  f"({r['minutes']:.1f} min in all)", flush=True)
    return rows


if __name__ == "__main__":
    main()
