"""Part 4c: per-digit forgetting against per-digit input correlations.

Van Rossum et al. (2000) and Gütig et al. (2003) show that STDP picks up input
correlations: correlated inputs fire the cell together, so their synapses gain more
causal pairs and are kept or strengthened. The question here: after 10 s and 50 s of
plasticity (part 4), do digits whose inputs are more correlated keep their accuracy
better?

One caveat first. The networks' inputs are independent Poisson trains whose rates are
the pixel intensities (snnlab's encoder). Two pixels are never correlated within a
few milliseconds, which is the correlation the papers use. What the rules can see is
co-activation: the pixels of the image on screen fire at high rates together for 200 ms,
and fire the same cells. So "input correlation" here is measured from the images:

    within       mean correlation between images of the same digit (how consistent its
                 input pattern is: the same pixels are co-active every time it is shown)
    channels     mean correlation between the digit's own pixels across its images (how
                 strongly its input channels co-vary: the closest image-level analogue
                 of the papers' correlated input group)
    between      mean correlation with images of the other digits (overlap)
    ink          total input rate of an image (Hz): sets how many spike pairs the
                 digit's synapses get, i.e. how fast van Rossum pulls them to w*
    drive kept   per digit, the correlation (over E cells) of its selective input
                 current before and after plasticity: mean image x weights, minus the
                 mean over digits. 1 = the digit's pattern over cells is intact.

Steps:
1. Per-digit test accuracy of the trained weights and of the weights saved by part 4
   (and part 4b, if run) at 10 s and 50 s, on the whole held-out test subset (1000
   images, ~100 per digit, never in a stream; 1 image = ~1 pp per digit). Frozen
   weights, exp002's protocol (snnlab inference only, no plasticity).
2. The measures above (NumPy, from the images and the saved weights).
3. Spearman correlations over the 10 digits between each measure and the accuracy change.
   With 10 digits, |rho| > 0.65 is needed for p < 0.05: treat this as a quick look.

Run after run_4_long.py (it needs the weight record), from the repository root:

    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_4c_digit_correlations.py"

Runtime: 18 tests of 1000 images (22 with part 4b), ~2-3 min each, 3 at a time:
~15-25 min. Saved tests load instead of running again.

Output: data/4_rule_comparison/4_long/digit_correlations_<stream>.npz / .json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_4_long as r4  # noqa: E402  (paths; puts common/ on sys.path)

TEST_IMAGES = 1000  # the whole held-out subset
EVAL = r4.OUT / "digit_eval"
MEASURES = ("within", "channels", "between", "ink", "drive_kept")
ACTIVE = 0.25  # a pixel counts as part of a digit when its mean intensity over the digit's images exceeds this


def weight_sets(folder):
    """{(network, variant): (path, [times in s])} from part 4's (and 4b's) weight record."""
    sets = {}
    for path in sorted(Path(folder).glob("*__*.npz")):
        network, variant = path.stem.split("__", 1)
        with np.load(path) as d:
            times = sorted(int(k[2:-1]) for k in d.files if k.startswith("w_") and k.endswith("s") and k != "w_0s")
        sets[(network, variant)] = (path, times)
    return sets


def _evaluate(job):
    """Predictions of one set of frozen weights on the test images (cached)."""
    network, variant, t_s, path, n_images, threads, rerun, folder = job
    import torch
    import trained_networks as tn

    torch.set_num_threads(threads)
    folder = Path(folder)
    scratch = folder / "scratch" / f"{network}_{variant}_{t_s}s"  # one per job: no shared files
    net = tn.load_network(network, scratch)
    if path is None:
        w = net.w_in
    else:
        with np.load(path) as d:
            w = d[f"w_{t_s}s"].astype(np.float64)
    pixels, labels = tn.load_mnist()
    ids, x, y = tn.test_set(pixels, labels, n_images)
    digest = hashlib.sha256(np.ascontiguousarray(w, dtype=np.float32).tobytes()).hexdigest()
    key = tn.settings_key("digit_eval", network, digest, ids.tolist())
    tick = time.perf_counter()
    result, loaded = tn.cached(folder / network / f"{variant}_{t_s}s.npz", key,
                               lambda: {"pred": tn.accuracy(net, w, x, y, scratch, tag=f"{variant}_{t_s}s")},
                               rerun=rerun)
    return dict(network=network, variant=variant, t_s=t_s, loaded=loaded,
                minutes=(time.perf_counter() - tick) / 60, accuracy=100.0 * float(np.mean(result["pred"] == y)))


def _ranks(a):
    """Ranks with ties averaged (accuracy changes are multiples of ~1 pp, so ties happen)."""
    a = np.asarray(a, dtype=float)
    ranks = np.empty(len(a))
    ranks[np.argsort(a, kind="mergesort")] = np.arange(len(a))
    for v in np.unique(a):
        ranks[a == v] = ranks[a == v].mean()
    return ranks


def spearman(a, b):
    """Spearman's rho over the 10 digits (nan if one side is constant)."""
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def input_measures(x, y, rate_hz):
    """Per-digit input structure from the test images (pixel rates in Hz)."""
    r = x.astype(np.float64) * rate_hz
    z = (r - r.mean(axis=1, keepdims=True)) / r.std(axis=1, keepdims=True)
    c = z @ z.T / r.shape[1]  # image x image correlation
    out = {k: np.zeros(10) for k in ("within", "channels", "between", "ink", "active_pixels", "count")}
    for d in range(10):
        m = y == d
        n = int(m.sum())
        block = c[np.ix_(m, m)]
        out["within"][d] = (block.sum() - np.trace(block)) / (n * (n - 1))
        out["between"][d] = c[np.ix_(m, ~m)].mean()
        out["ink"][d] = r[m].sum(axis=1).mean()
        own = x[m].mean(axis=0) > ACTIVE  # the digit's own pixels
        out["active_pixels"][d] = own.sum()
        sub = r[m][:, own]
        sub = sub[:, sub.std(axis=0) > 0]  # a pixel that never changes has no correlation
        cc = np.corrcoef(sub.T)  # pixel x pixel, across the digit's images
        k = cc.shape[0]
        out["channels"][d] = (cc.sum() - np.trace(cc)) / (k * (k - 1))
        out["count"][d] = n
    return out


def drive_kept(x, y, rate_hz, w0, w):
    """Per digit: correlation over E cells of its selective drive before and after."""
    means = np.stack([x[y == d].mean(axis=0) for d in range(10)]).astype(np.float64) * rate_hz
    h0, h = means @ w0, means @ w  # [10 digits, n_E] input current (uS x Hz)
    s0, s = h0 - h0.mean(axis=0), h - h.mean(axis=0)  # remove what all digits share
    kept = np.array([np.corrcoef(s0[d], s[d])[0, 1] for d in range(10)])
    change = (h.sum(axis=1) - h0.sum(axis=1)) / h0.sum(axis=1)
    return kept, change


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stream", choices=["ten_digits", "one_digit"], default="ten_digits")
    parser.add_argument("--images", type=int, default=TEST_IMAGES, help="test images (at most 1000)")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="part 4's smoke weights and 100 test images")
    parser.add_argument("--rerun", action="store_true", help="test the weights again even if saved")
    args = parser.parse_args()
    import trained_networks as tn

    tag = f"{args.stream}_smoke" if args.smoke else args.stream
    n_images = 100 if args.smoke else min(args.images, TEST_IMAGES)
    folder = r4.OUT / "weights" / tag
    sets = weight_sets(folder)
    if not sets:
        raise FileNotFoundError(f"no weight record in {folder}: run run_4_long.py first")
    networks = sorted({n for n, _ in sets}, key=r4.NETWORKS.index)
    threads = args.threads or max(1, (os.cpu_count() or 1) // args.workers)
    eval_dir = EVAL / tag
    jobs = [(n, "trained", 0, None, n_images, threads, args.rerun, str(eval_dir)) for n in networks]
    jobs += [(n, v, t, str(p), n_images, threads, args.rerun, str(eval_dir))
             for (n, v), (p, times) in sets.items() for t in times]
    print(f"{len(jobs)} tests of {n_images} images, {args.workers} at a time ({folder})", flush=True)
    started = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(_evaluate, j) for j in jobs]):
            r = f.result()
            rows.append(r)
            how = "loaded" if r["loaded"] else f"{r['minutes']:.1f} min"
            print(f"  {r['network']:5s} {r['variant']:12s} {r['t_s']:3d} s: {r['accuracy']:5.1f} % ({how})",
                  flush=True)

    # measures and correlations (main process; no simulation)
    pixels, labels = tn.load_mnist()
    ids, x, y = tn.test_set(pixels, labels, n_images)
    arrays, meta = {}, dict(stream=args.stream, smoke=args.smoke, test_images=n_images, networks={},
                            measures=list(MEASURES), runs=rows)
    for net_name in networks:
        net = tn.load_network(net_name, eval_dir / "scratch" / "analysis")
        rate_hz = net.proto["input_rate_hz"]
        w0 = net.w_in
        inputs = input_measures(x, y, rate_hz)
        for k, v in inputs.items():
            arrays[f"{net_name}__input_{k}"] = v  # per network: each has its own input rate
        with np.load(eval_dir / net_name / "trained_0s.npz") as d:
            pred0 = d["pred"]
        acc0 = np.array([100.0 * np.mean(pred0[y == d] == d) for d in range(10)])
        arrays[f"{net_name}__trained__acc_digit"] = acc0
        info = dict(variants={}, trained_accuracy=100.0 * float(np.mean(pred0 == y)))
        for (n, variant), (path, times) in sets.items():
            if n != net_name:
                continue
            info["variants"][variant] = dict(times=times, rho={})
            with np.load(path) as wd:
                for t in times:
                    with np.load(eval_dir / net_name / f"{variant}_{t}s.npz") as d:
                        pred = d["pred"]
                    acc = np.array([100.0 * np.mean(pred[y == d] == d) for d in range(10)])
                    kept, change = drive_kept(x, y, rate_hz, w0, wd[f"w_{t}s"].astype(np.float64))
                    key = f"{net_name}__{variant}__"
                    arrays[key + f"acc_digit_{t}s"] = acc
                    arrays[key + f"dacc_digit_{t}s"] = acc - acc0
                    arrays[key + f"drive_kept_{t}s"] = kept
                    arrays[key + f"drive_change_{t}s"] = change
                    values = dict(inputs, drive_kept=kept)
                    rho = {m: spearman(values[m], acc - acc0) for m in MEASURES}
                    info["variants"][variant]["rho"][f"{t}s"] = rho
                    info["variants"][variant][f"accuracy_{t}s"] = 100.0 * float(np.mean(pred == y))
                    print(f"  {net.label:5s} {variant:12s} {t:3d} s: accuracy change per digit "
                          + " ".join(f"{v:+5.1f}" for v in acc - acc0)
                          + " | rho " + ", ".join(f"{m} {r:+.2f}" for m, r in rho.items()), flush=True)
        meta["networks"][net_name] = info
    out = r4.OUT / ("smoke" if args.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"digit_correlations_{args.stream}.npz", **arrays)
    (out / f"digit_correlations_{args.stream}.json").write_text(json.dumps(meta, indent=1, default=float))
    print(f"saved {out / ('digit_correlations_' + args.stream)}.npz in {(time.perf_counter() - started) / 60:.1f} min",
          flush=True)


if __name__ == "__main__":
    main()
