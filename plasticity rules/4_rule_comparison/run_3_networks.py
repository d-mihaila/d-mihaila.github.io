"""Part 3: the four rule variants in the trained PING and COBA networks (10 s).

Variants (colour in every figure) and the section-3 condition behind each:

    frozen                    frozen     no plasticity (the control)
    van Rossum: STDP          vr         restricted pairing, noise sigma, w* = trained fixed point
    van Rossum: STDP + ADS    vr_cell    + van Rossum's scaling, each cell held at its frozen rate
    Gütig                     gutig      all-to-all, alpha = 1.05, mu puts the fixed point at w*
    calcium                   calcium    Graupner & Brunel, cortical-slices fit, two-state strength

Everything else is section 3's protocol (common/trained_networks.py, notebook 3.1):
exp022's trained PING and COBA (TR02), only X->E plastic, 50 presentations of
200 ms = 10 s without reset, STDP 10x and ADS 100x faster than the papers,
calcium at its paper's speed; accuracy of frozen copies of the weights at 0, 5
and 10 s on the same 500 test images with the same Poisson spikes.

Section 3 already simulated these conditions with exactly these settings. This
script uses section 3's folder as its cache (the same settings key), so saved
runs load in seconds; anything missing is simulated, in parallel, and saved
there. Then it computes what the notebook plots and writes one compact file per
stream: plasticity rules/data/4_rule_comparison/3_networks/<stream>.npz.

From the repository root:

    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_3_networks.py"
    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_3_networks.py" --stream both

--stream ten_digits (default: 50 different images, 5 per digit) | one_digit (one
image of a 2, 50 times) | both. --rerun simulates again. If nothing is cached, a
stream takes 2-3 h with --workers 3 (each plastic step ~12 ms on 784 x 1024).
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

OUT = FOLDER / "data" / "4_rule_comparison" / "3_networks"
NETWORKS = ("ping", "coba")
VARIANTS = {"frozen": "frozen", "vr": "vr", "vr_ads": "vr_cell", "gutig": "gutig", "calcium": "calcium"}
SECTION3 = {"one_digit": "02_one_digit", "ten_digits": "03_ten_digits"}
OPTIONS = {"one_digit": dict(digit=2, same_image=True), "ten_digits": dict(per_class=5)}
SIZES = {"E": 1024, "I": 256}
WINDOWS_MS = {"start": (0.0, 2000.0), "end": (8000.0, 10000.0)}  # ISIs and spectra
RASTER_MS = {"start": (0.0, 250.0), "end": (9750.0, 10000.0)}
LIN_EDGES = np.linspace(0.0, 0.45, 181)  # weight histograms (uS), linear (calcium reaches 1.69 x 0.25)
SNAPSHOTS = {"0 s": 0, "5 s": 25, "10 s": 50}


def cache_dir(stream, where):
    if where == "section3":
        return FOLDER / "data" / "3_trained_networks" / SECTION3[stream]
    return OUT / "cache" / stream


def _work(job):
    """One condition of one network in a fresh process: simulate (or load), then accuracy."""
    stream, cache, network, condition, threads, rerun = job
    import torch

    import trained_networks as tn

    torch.set_num_threads(threads)
    exp = tn.setup(stream, "full", NETWORKS, **OPTIONS[stream], out=cache)
    result, loaded, seconds = tn.run_condition(exp, network, condition, rerun=rerun)
    tick = time.perf_counter()
    tn.accuracy_for(exp, network, condition, result, rerun=rerun)
    return dict(network=network, condition=condition, loaded=loaded, minutes=seconds / 60,
                accuracy_minutes=(time.perf_counter() - tick) / 60, ms_per_step=float(result["ms_per_step"]))


def _run_jobs(jobs, workers):
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_work, j) for j in jobs]
        for f in as_completed(futures):
            r = f.result()
            rows.append(r)
            print(f"  {r['network']:5s} {r['condition']:8s} {'loaded' if r['loaded'] else 'simulated'} "
                  f"in {r['minutes']:6.1f} min ({r['ms_per_step']:5.2f} ms/step when simulated), "
                  f"accuracy {r['accuracy_minutes']:4.1f} min", flush=True)
    return rows


# ---------------------------------------------------------------------------
# What the notebook plots
# ---------------------------------------------------------------------------


def pooled_isis(times_ms, cells, start, stop):
    """Interspike intervals (ms) inside [start, stop), pooled over cells, and the
    mean coefficient of variation over cells with at least three intervals."""
    keep = (times_ms >= start) & (times_ms < stop)
    t, c = times_ms[keep].astype(float), cells[keep].astype(np.int64)
    order = np.lexsort((t, c))
    t, c = t[order], c[order]
    same = c[1:] == c[:-1]
    isis, owner = np.diff(t)[same], c[1:][same]
    cvs = []
    for cell in np.unique(owner):
        d = isis[owner == cell]
        if d.size >= 3:
            cvs.append(d.std() / d.mean())
    return isis, (float(np.mean(cvs)) if cvs else float("nan"))


def window_spikes(result, pop, window):
    t = result[f"{pop}_time_ms"]
    keep = (t >= window[0]) & (t < window[1])
    return t[keep].astype(np.float32), result[f"{pop}_cell"][keep].astype(np.int16)


def weight_stats(current, initial):
    """Histogram and statistics of the existing synapses (initial > 0)."""
    import trained_networks as tn

    present = initial > 0
    w = current[present].astype(np.float64)
    return dict(
        hist_log=np.histogram(w[w > 0], bins=tn.HIST_EDGES)[0],
        hist_lin=np.histogram(w, bins=LIN_EDGES)[0],
        mean=float(w.mean()),
        sd=float(w.std()),
        median=float(np.median(w)),
    )


def analyse(stream, cache):
    """Measures of every network and variant of one stream (loads cached runs)."""
    import measures as ms
    import trained_networks as tn

    exp = tn.setup(stream, "full", NETWORKS, **OPTIONS[stream], out=cache)
    arrays, meta = {}, dict(stream=stream, cache=str(cache), points=exp.points, networks={}, variants=VARIANTS)
    cfg = dict(ms.SETTINGS)
    for net_name in NETWORKS:
        net = exp.nets[net_name]
        initial = net.w_in
        meta["networks"][net_name] = dict(label=net.label, trained_accuracy=None, conditions={})
        for variant, condition in VARIANTS.items():
            tick = time.perf_counter()
            result, loaded, _ = tn.run_condition(exp, net_name, condition)
            pred = tn.accuracy_for(exp, net_name, condition, result)
            key = f"{net_name}__{variant}__"
            # accuracy at 0, 5, 10 s (overall and per digit)
            acc = [100.0 * float(np.mean(pred[p] == exp.test_y)) for p in exp.points]
            per_digit = [[100.0 * float(np.mean(pred[p][exp.test_y == d] == d)) for d in range(10)]
                         for p in exp.points]
            arrays[key + "acc"] = np.array(acc)
            arrays[key + "acc_per_digit"] = np.array(per_digit)
            # rates per presentation (200 ms)
            rates = ms.presentation_rates(result, SIZES)
            for pop, r in rates.items():
                arrays[key + f"rate_{pop}"] = np.asarray(r, dtype=float)
            # per 1-s block: rhythm, spectrum peak, ISI CV, PING cycles
            m = ms.stream_measures(result, SIZES, block_presentations=5)
            for pop in net.pops:
                for k in ("rate_hz", "rhythm_contrast", "rhythm_frequency_hz", "spectral_peak_hz",
                          "band_power_share", "isi_cv_mean", "active_fraction"):
                    arrays[key + f"block_{pop}_{k}"] = np.asarray(m[pop][k], dtype=float)
            if "cycles" in m:
                arrays[key + "block_participation"] = m["cycles"]["participation"]
                arrays[key + "block_cycle_rate_hz"] = m["cycles"]["cycle_rate_hz"]
            # ISIs and spectra at the start and the end (2-s windows)
            for wname, (a, b) in WINDOWS_MS.items():
                isis, cv = pooled_isis(result["E_time_ms"], result["E_cell"], a, b)
                arrays[key + f"isi_hist_{wname}"] = np.histogram(isis, ms.ISI_EDGES_MS)[0]
                arrays[key + f"isi_cv_{wname}"] = np.array(cv)
                raster = ms.dense_raster(result["E_time_ms"], result["E_cell"], a, b, cfg["dt_ms"], SIZES["E"])
                _, spectrum = ms.spectrum_measures(raster, cfg)
                if spectrum.get("status") == "ok":
                    arrays[key + f"spec_f_{wname}"] = np.asarray(spectrum["frequencies_hz"], dtype=float)
                    arrays[key + f"spec_p_{wname}"] = np.asarray(spectrum["power"], dtype=float)
            # rasters (all cells; the notebook shows a subset)
            for wname, window in RASTER_MS.items():
                for pop in net.pops:
                    t, c = window_spikes(result, pop, window)
                    arrays[key + f"raster_{pop}_t_{wname}"] = t
                    arrays[key + f"raster_{pop}_c_{wname}"] = c
            # weights at 0, 5 and 10 s
            for label, boundary in SNAPSHOTS.items():
                snap = f"w_snapshot_{boundary:03d}"
                current = result[snap].astype(np.float64) if snap in result else initial
                stats = weight_stats(current, initial)
                tag = label.replace(" ", "")
                for k, v in stats.items():
                    arrays[key + f"w_{k}_{tag}"] = np.asarray(v)
            for k in ("w_rel_abs_change", "w_rel_net_change", "w_correlation", "w_mean_existing"):
                if k in result:
                    arrays[key + k] = np.asarray(result[k], dtype=float)
            meta["networks"][net_name]["conditions"][variant] = dict(
                condition=condition, loaded=bool(loaded), accuracy=acc,
                label=tn.CONDITIONS[condition]["label"], seconds=time.perf_counter() - tick)
            print(f"  {net.label:5s} {variant:8s} ({condition}): accuracy "
                  f"{' -> '.join(f'{a:.1f}' for a in acc)} %, E {np.mean(rates['E']):.1f} Hz", flush=True)
        meta["networks"][net_name]["trained_accuracy"] = meta["networks"][net_name]["conditions"]["frozen"]["accuracy"][0]
        meta["networks"][net_name]["parameters"] = exp.params[net_name]
    arrays["weight_edges_log"] = tn.HIST_EDGES
    arrays["weight_edges_lin"] = LIN_EDGES
    arrays["isi_edges_ms"] = ms.ISI_EDGES_MS
    meta["plan_labels"] = [int(item["label"]) for item in exp.plan]
    meta["duration_s"] = exp.duration_s
    meta["test_images"] = int(len(exp.test_y))
    return arrays, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stream", choices=["ten_digits", "one_digit", "both"], default="ten_digits")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--cache", choices=["section3", "here"], default="section3",
                        help="section3: share section 3's saved runs (default); here: a separate cache")
    parser.add_argument("--rerun", action="store_true",
                        help="simulate again even if a run with these settings is saved (overwrites it)")
    args = parser.parse_args()
    streams = ["ten_digits", "one_digit"] if args.stream == "both" else [args.stream]
    threads = args.threads or max(1, (os.cpu_count() or 1) // args.workers)
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for stream in streams:
        cache = cache_dir(stream, args.cache)
        print(f"{stream}: cache {cache}", flush=True)
        jobs = [(stream, cache, n, "frozen", threads, args.rerun) for n in NETWORKS]
        print("frozen runs (the ADS goals) and the trained accuracy:", flush=True)
        rows = _run_jobs(jobs, min(args.workers, len(jobs)))
        plastic = [c for c in VARIANTS.values() if c != "frozen"]
        print(f"plastic runs ({len(plastic) * len(NETWORKS)}):", flush=True)
        rows += _run_jobs([(stream, cache, n, c, threads, args.rerun) for n in NETWORKS for c in plastic],
                          args.workers)
        print("measures:", flush=True)
        arrays, meta = analyse(stream, cache)
        meta["runs"] = rows
        np.savez_compressed(OUT / f"{stream}.npz", **arrays)
        (OUT / f"{stream}.json").write_text(json.dumps(meta, indent=1, default=float))
        print(f"saved {OUT / stream}.npz", flush=True)
    print(f"part 3 done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
