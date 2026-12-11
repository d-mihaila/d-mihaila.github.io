"""Part 7: PING and COBA until every rule has settled, without repeating any run that exists.

The weights. Both networks are exp022's rate-penalty cells: ping__rt25hz__seed42 and
coba__rt25hz__seed42 (one-sided quadratic penalty above 25 Hz, strength 0.041; final epoch 50).
Every matrix they use is bit-identical to the export in data/exp022-rate_penalty_training/
(checked on 3 Dec, and again by this script before it simulates anything). So parts 3-6 already
ran on these weights, and w*, mu, lambda and the ADS goals (trained_networks.rule_parameters,
from these weights) stay as they are: w* = 0.0353 uS (PING), 0.0239 uS (COBA).

Why. At 50 s (parts 4 and 4b) only some rules had settled:

    PING  calcium settled (~5-10 s). van Rossum's accuracy still fell (72.8 -> 66.4 % over 40-50 s) and
          his E rate rose; with ADS 100x the cells sat at their goals but the pull still grew; ADS 10x
          had not caught up; Gütig had barely moved (b +0.05, scatter growing linearly).
    COBA  calcium settled (~5 s); van Rossum (noise) settled by ~25-30 s (accuracy ~49 %, pull, scatter
          and rates flat). With ADS 100x the rates sat at their goals but the weights' scatter grew
          without stopping (0.65 -> 6.3 w*). Gütig ran away (E rate 18 -> 32 Hz, accuracy 91 -> 52 %).

What runs (MODES has the lengths and the reasons). PING's runs are queued first.

    PING  vr, vr_ads (ADS 100x): continued from part 4's 50-s runs to 200 s
          vr_no_noise, vr_ads_no_noise: new, 200 s
          gutig_x5: new, 300 s (rule time 1500 s); gutig_x2p5: new, 200 s (the check)
          frozen: continued to 300 s
    COBA  vr: not run (settled at 50 s); vr_no_noise: new, 0-50 s
          vr_ads: continued to 200 s; vr_ads_no_noise: new, 200 s
          gutig_x5, gutig_x2p5: new, 200 s (rule time 1000 and 500 s); frozen: continued to 200 s
    read only (both): calcium (settled), gutig x1 (50 s; the lambda check at rule time 50 s),
          vr_ads_slow (ADS 10x, part 4b: does not settle; ADS 100x is used instead)
    New runs' 0-50 s goes into part 4's cache, like part 4's own runs.

lambda multiplies all of Gütig's updates: it leaves the weights his drift heads for unchanged
and shortens the way there. It adds random spread (~sqrt(lambda) at the same rule time).
x2.5 and x5 overlap at rule times 50-500 s, so the run checks itself: where they meet, their
accuracy and pull must agree (notebook Tables 1-2).

How a run continues. run_stream keeps the network's state from one presentation to the next,
but the cache does not save it. Runs are made in 50-s segments (50-100, 100-150, ... s), each saved
when done, so an interrupted run loses at most the segment it was in. A segment starts with:
  - the weights saved at its start (exact);
  - ADS's rate sensor saved at its start (exact), and its integral term rebuilt from all saved spikes
    (the rebuilt sensor matches the saved one to <0.07 Hz of ~17 Hz);
  - the following presentations' input spikes (exact: the encoder is seeded per presentation);
  - neurons, conductances and STDP traces at rest, as at 0 s: a start-up transient of a few tens of
    ms, and the spike pairs across the boundary are lost (1 boundary in 250 presentations);
  - van Rossum's noise from seed 1001 + the segment's first presentation (0-50 s used 1000).
Every run restarts this way every 50 s, the frozen network included, so like is compared with like.
If a run has not settled (notebook Table 3), --networks <net> --variants <run> --until <end> continues
it from its last end and runs nothing again.

From the repository root (--smoke takes minutes; with && the full run starts only if it succeeded):

    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_7_steady_state.py" --smoke && \
    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_7_steady_state.py"

Runtime: PING ~12 million plastic steps (Gütig x5, 3 million, is the longest run), COBA ~7.5 million;
the frozen runs are cheap (~0.3-1 ms/step). Part 4 ran at ~11.5 ms/step with four runs side by side.
With 6 runs side by side (default): PING's summary after ~12-13 h, COBA's after ~15-18 h.
--workers 8 on a machine with 12+ cores and 32 GB is a little faster. Every saved segment is loaded,
never simulated again: a stopped run restarts where it stopped.

Output:
    data/4_rule_comparison/7_steady/<network>.npz / .json    per network, every variant stitched
    data/4_rule_comparison/7_steady/weights/<network>__<variant>.npz   X->E at 0, 25, 50, 100, 150, 200,
        300 s and the end
    data/4_rule_comparison/7_steady/cache/full/<network>/<condition>__<start>-<end>s.npz   the segments
        (full results: every spike time and cell, per-cell counts, X->E matrices, ADS sensor)
    data/4_rule_comparison/4_long/cache/ten_digits/<network>/<condition>.npz   new 0-50 s runs
What is recorded over time, for every variant:
    test accuracy (500 images; and per digit): every 5 s to 50 s, every 25 s after
    the full X->E matrix: every 5 s to 50 s, every 10 s and at every accuracy point after
    from those, in <network>.npz: pull, shift, scatter, weight histograms, weak/near/strong group means,
        the speed of the weights (mean |change| between snapshots), and 450 single synapses (150 weak,
        150 near w*, 150 strong; the same in every variant) at every snapshot
    E (and I) rates per presentation; per 1 s: rate, rhythm contrast, gamma peak, ISI CV, ISI histogram,
        active fraction, PING cycles (participation, cycle rate); each cell's rate vs its ADS goal per 5 s
Before anything is simulated (also by --smoke), part 4's 0-50 s runs are loaded and the weights are
checked against the export: if a continued run is missing or the weights differ, part 7 stops.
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
from contextlib import contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_4_long as r4  # noqa: E402  (part 4's stream and cache; puts common/ on the path)
import speed_match as sm  # noqa: E402  (pull_and_scatter)

FOLDER = HERE.parent
OUT = FOLDER / "data" / "4_rule_comparison" / "7_steady"
NETWORKS = ("ping", "coba")  # PING first: its runs are queued before COBA's
SEGMENT_SEED = 1001  # van Rossum's noise after 50 s: seed 1001 + first presentation of the segment (0-50 s: 1000)
STREAM_S = 600  # the stream is built for 600 s, so its order never depends on --until
MODES = {
    # part 4's preset (0-50 s), the segment ends that may be run, how often accuracy and weights are taken,
    # and how long each run goes by default (50 = part 4's 0-50 s only; a continued run at 50 s is not run)
    "full": dict(preset="long50", a_s=50, ends=tuple(range(100, 601, 50)), acc_every_s=25, snap_every_s=10,
                 until=dict(
                     ping=dict(vr=200, vr_ads=200, vr_no_noise=200, vr_ads_no_noise=200, gutig_x2p5=200, gutig_x5=300),
                     coba=dict(vr=50, vr_ads=200, vr_no_noise=50, vr_ads_no_noise=200, gutig_x2p5=200, gutig_x5=200))),
    "smoke": dict(preset="long50_smoke", a_s=2, ends=(3, 4, 5, 6), acc_every_s=1, snap_every_s=1,
                  until=dict(
                      ping=dict(vr=4, vr_ads=4, vr_no_noise=4, vr_ads_no_noise=4, gutig_x2p5=4, gutig_x5=6),
                      coba=dict(vr=2, vr_ads=4, vr_no_noise=2, vr_ads_no_noise=4, gutig_x2p5=4, gutig_x5=4))),
}
# Why these lengths (fits to part 4's 50-s runs, and the two-cell bench):
#   PING  van Rossum's pull b relaxes with tau ~22 s (STDP) and ~35 s (ADS 100x): 95 % by 65-105 s, but his
#         accuracy and rate had not levelled off at 50 s: 200 s. Gütig is 15-23x slower per synapse (bench):
#         tau ~320-500 s at lambda x1, 95 % at rule time ~1000-1500 s: lambda x5 for 300 s.
#   COBA  van Rossum (noise) settled by ~25-30 s (b tau 11 s, -0.51; scatter, accuracy ~49 % and rates flat):
#         not run again; without noise 0-50 s, extended only if Table 3 says so. ADS 100x holds the rates
#         but the weights' scatter keeps growing (0.65 -> 6.3 w* by 50 s): 200 s. Gütig runs away (E rate
#         18 -> 32 Hz, accuracy 91 -> 52 %, still falling); he is 9.5-17x slower than van Rossum per synapse
#         (tau ~100-190 s at lambda x1): x5 for 200 s = rule time 1000 s. Calcium settled in ~5 s (both).
#   lambda x2.5 for 200 s is the check in both: it meets x5 at rule times 50-500 s.
EXPORT = HERE.parent / "data" / "exp022-rate_penalty_training" / "weights"  # the friend's export, for the check
SLOW_ADS = dict(rule="vanrossum", noise=True, homeostasis="cell", settings=dict(k_scaling=10.0),
                label="van Rossum + cell homeostasis, ADS 10x (paper ordering)")  # = run_4b_slow_ads.SPEC
# variant -> (condition in the caches, spec to register (None: already in trained_networks), lambda factor)
VARIANTS = {
    "frozen": ("frozen", None, 1.0),
    "vr": ("vr", None, 1.0),
    "vr_ads": ("vr_cell", None, 1.0),
    "vr_no_noise": ("vr_no_noise", None, 1.0),
    "vr_ads_no_noise": ("vr_cell_no_noise", dict(rule="vanrossum", noise=False, homeostasis="cell",
                                                 label="van Rossum + cell homeostasis (ADS 100x), no noise"), 1.0),
    "gutig_x2p5": ("gutig_x2p5", dict(rule="gutig", settings=dict(k_stdp=25.0), label="Gütig, lambda x 2.5"), 2.5),
    "gutig_x5": ("gutig_x5", dict(rule="gutig", settings=dict(k_stdp=50.0), label="Gütig, lambda x 5"), 5.0),
    "gutig": ("gutig", None, 1.0),
    "calcium": ("calcium", None, 1.0),
    "vr_ads_slow": ("vr_cell_slow", SLOW_ADS, 1.0),
}
CONTINUED = ("frozen", "vr", "vr_ads")  # 0-50 s exists in part 4's cache: never simulated here
NEW = ("vr_no_noise", "vr_ads_no_noise", "gutig_x2p5", "gutig_x5")  # 0-50 s simulated if missing
RUN = CONTINUED + NEW
READ_ONLY = ("gutig", "calcium", "vr_ads_slow")
GROUPS = {"weak": (0.0, 0.5), "near": (0.8, 1.25), "strong": (2.0, np.inf)}  # trained weight / w*
TRACKED_PER_GROUP = 150  # single synapses followed through every snapshot (the same ones in every variant)
RECORD_S = {"full": (25, 50, 100, 150, 200, 300, 400, 500, 600), "smoke": (1, 2, 3, 4, 5, 6)}  # full matrices kept
BLOCK_KEYS = ("rate_hz", "rhythm_contrast", "spectral_peak_hz", "isi_cv_mean", "active_fraction")


# ---------------------------------------------------------------------------
# Setup: part 4's experiment and the stream after it
# ---------------------------------------------------------------------------


def setup(mode):
    """Part 4's experiment (networks, test images, 0-50 s stream, cache) and the full stream."""
    cfg = MODES[mode]
    cache4 = r4.OUT / "cache" / ("ten_digits_smoke" if mode == "smoke" else "ten_digits")
    tn, exp = r4.setup("ten_digits", cfg["preset"], cache4)
    for condition, spec, _ in VARIANTS.values():
        if spec is not None:
            if tn.CONDITIONS.setdefault(condition, spec) != spec:
                raise ValueError(f"{condition!r} is registered with another spec")
        elif condition not in tn.CONDITIONS:
            raise KeyError(f"trained_networks.CONDITIONS has no {condition!r}")
    pres_s = _pres_s(exp)
    total = int(round(STREAM_S / pres_s))
    used = {item["image"] for item in exp.plan}
    more = [item for item in tn.balanced_stream(exp.labels, total // 10) if item["image"] not in used]
    plan = (list(exp.plan) + more)[:total]
    if len(plan) < total or len({item["image"] for item in plan}) != len(plan):
        raise ValueError("the stream is too short or repeats an image")
    if set(exp.test_ids.tolist()) & {item["image"] for item in plan}:
        raise ValueError("stream images overlap the test images")
    return tn, exp, plan


def _pres_s(exp):
    return next(iter(exp.nets.values())).proto["presentation_ms"] / 1000


def segments(mode, exp, until):
    """(start, stop) presentations of the segments after part 4's 0-50 s, up to ``until`` s (none at 50 s)."""
    cfg = MODES[mode]
    if until != exp.duration_s and until not in cfg["ends"]:
        raise ValueError(f"an end must be {exp.duration_s:g} s or one of {cfg['ends']} s")
    pres_s = _pres_s(exp)
    bounds = [len(exp.plan)] + [int(round(e / pres_s)) for e in cfg["ends"] if e <= until]
    return list(zip(bounds[:-1], bounds[1:]))


def _guard(path):
    def missing():
        raise FileNotFoundError(f"{path} is not saved (or was saved with other settings); not simulating it here")
    return missing


def part4_run(tn, exp, network, condition, *, simulate=False):
    """A 0-50 s run from part 4's cache. simulate=False: load only, never run it again."""
    if simulate:
        result, loaded, seconds = tn.run_condition(exp, network, condition)
        return result, loaded, seconds
    net = exp.nets[network]
    params = tn.condition_params(exp, network, condition)
    goals = part4_goals(tn, exp, network) if tn.CONDITIONS[condition].get("homeostasis") else None
    key = tn.stream_key(net, exp.plan, condition, params, goals,
                        extra=dict(snapshots=exp.settings["snapshots"], mask=exp.mask is not None))
    path = exp.out / network / f"{condition}.npz"
    result, _ = tn.cached(path, key, _guard(path))
    return result, True, 0.0


def part4_goals(tn, exp, network):
    """Each E cell's rate in part 4's frozen run: ADS's goals in every segment."""
    frozen, _, _ = part4_run(tn, exp, network, "frozen")
    return frozen["per_cell_E"].sum(axis=0) / exp.duration_s


def part4_accuracy(tn, exp, network, condition, result, *, simulate=False):
    if simulate:
        return tn.accuracy_for(exp, network, condition, result)
    key = tn.settings_key(condition, exp.test_ids.tolist(), exp.points, result["input_sha"].tolist(),
                          float(result["w_mean"][-1]) if "w_mean" in result else 0.0)
    path = exp.out / network / f"accuracy_{condition}.npz"
    pred, _ = tn.cached(path, key, _guard(path))
    return pred


# ---------------------------------------------------------------------------
# Continuing a run
# ---------------------------------------------------------------------------


def sensor_state(history, goals, tau_ms, dt_ms, steps):
    """ADS's rate sensor and integral after every step so far, from the spikes of all segments.

    The sensor starts at the goal, decays by d = exp(-dt/tau) per step and jumps by 1000/tau Hz
    at each spike (network_rules._homeostasis); the integral sums dt (goal - sensor) over steps.
    """
    d = math.exp(-dt_ms / tau_ms)
    gain = 1000.0 / tau_ms
    s_parts, c_parts, offset = [], [], 0
    for part in history:
        s_parts.append(np.rint(part["E_time_ms"].astype(np.float64) / dt_ms).astype(np.int64) + offset)
        c_parts.append(part["E_cell"].astype(np.int64))
        offset += len(part["E_counts"]) * steps
    s, cell, n = np.concatenate(s_parts), np.concatenate(c_parts), offset
    goals = np.asarray(goals, dtype=np.float64)
    rate = goals * d**n + np.bincount(cell, weights=gain * d ** (n - 1 - s), minlength=goals.size)
    summed = goals * d * (1 - d**n) / (1 - d) + np.bincount(
        cell, weights=gain * (1 - d ** (n - s)) / (1 - d), minlength=goals.size)
    integral = (dt_ms / 1000.0) * (n * goals - summed)
    return rate, integral


def start_state(tn, condition, params, goals, history, steps, dt_ms):
    """Weights (and ADS state) at the end of the last segment."""
    last = history[-1]
    n = len(last["E_counts"])
    if condition == "frozen":
        return None, None, {}
    w = last[f"w_snapshot_{n:03d}"].astype(np.float64)
    if not tn.CONDITIONS[condition].get("homeostasis"):
        return w, None, {}
    if tn.CONDITIONS[condition]["homeostasis"] != "cell":
        raise NotImplementedError("only cell homeostasis is continued")
    saved = last["sensor_hz"][-1].astype(np.float64)
    rate, integral = sensor_state(history, goals, params["scaling"]["tau_rate_ms"], dt_ms, steps)
    miss = float(np.abs(rate - saved).max())
    if miss > 0.5:  # Hz; 0.01-0.07 Hz in part 4's runs (float32 sums)
        raise RuntimeError(f"the rebuilt ADS sensor misses the saved one by {miss:.2f} Hz")
    return w, dict(rate=saved, integral=integral), dict(sensor_rebuild_max_hz=miss,
                                                        integral_mean=float(integral.mean()))


def resumed_net(tn, net, w, path):
    """The network with the plastic matrix replaced (its checkpoint written to ``path``)."""
    import torch

    parameters = dict(net.parameters)
    ref = parameters[tn.KEY]
    parameters[tn.KEY] = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).to(ref.dtype).reshape(ref.shape)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = tn.write_checkpoint(net.bundle, parameters, path)
    return dataclasses.replace(net, parameters=parameters, checkpoint=checkpoint)


@contextmanager
def continued(tn, offset, inject):
    """Inputs of presentations offset, offset + 1, ...; ADS's state set at the first step."""
    import torch

    encode, homeostasis = tn.encode, tn.nr._homeostasis
    fired = []

    def shifted(pixels, image, proto, index, seed=tn.ENCODER_SEED):
        return encode(pixels, image, proto, index + offset, seed=seed)

    def injected(cfg, w, post, state, dt_ms, delta):
        if not fired:
            state = dict(state)
            for k in ("rate", "integral"):
                ref = state[k]
                state[k] = torch.as_tensor(inject[k], dtype=ref.dtype, device=ref.device).reshape(ref.shape)
            fired.append(True)
        return homeostasis(cfg, w, post, state, dt_ms, delta)

    tn.encode = shifted
    if inject is not None:
        tn.nr._homeostasis = injected
    try:
        yield fired
    finally:
        tn.encode, tn.nr._homeostasis = encode, homeostasis


def _sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    return h.hexdigest()[:16]


def run_segment(tn, exp, mode, plan, network, condition, params, goals, history, start, stop, cache, *,
                simulate=True, rerun=False):
    """Presentations start..stop of one condition, continued from the end of ``history``."""
    cfg = MODES[mode]
    net = exp.nets[network]
    proto = net.proto
    pres_s = proto["presentation_ms"] / 1000
    t0, t1 = start * pres_s, stop * pres_s
    every = int(round(cfg["snap_every_s"] / pres_s))
    acc_every = int(round(cfg["acc_every_s"] / pres_s))
    # weights every snap_every_s and at every accuracy point
    snaps = tuple(sorted(set(range(0, stop - start + 1, every)) | set(range(acc_every, stop - start + 1, acc_every))))
    w, inject, info = start_state(tn, condition, params, goals, history, proto["steps"], proto["dt_ms"])
    spec = tn.CONDITIONS[condition]
    key = tn.settings_key(
        "segment/v1", net.spec["cell"], net.spec["checkpoint_sha256"], condition, spec,
        params if spec["rule"] else None,
        None if goals is None else np.round(np.asarray(goals), 6).tolist(),
        [item["image"] for item in plan[start:stop]], start, snaps, SEGMENT_SEED + start,
        None if w is None else _sha(w), None if inject is None else _sha(inject["rate"], inject["integral"]))
    path = cache / network / f"{condition}__{t0:g}-{t1:g}s.npz"

    def compute():
        if not simulate:
            _guard(path)()
        if w is None:
            run_net, request = net, None
        else:
            run_net = resumed_net(tn, net, w, cache / "scratch" / f"{network}_{condition}_{t0:g}s.pth")
            request = tn.plasticity_request(condition, params, goals, seed=SEGMENT_SEED + start, dt_ms=proto["dt_ms"])
        with continued(tn, start, inject) as fired:
            out = tn.run_stream(run_net, plan[start:stop], exp.pixels, request, snapshots=snaps,
                                noise_seed=SEGMENT_SEED + start if request is not None else None,
                                label=f"{net.label} {condition} {t0:g}-{t1:g} s")
        if inject is not None and not fired:
            raise RuntimeError("ADS's state was not set at the start of the segment")
        if w is not None:  # the run must start from w, not from the trained weights
            present = w > 0
            c_trained = float(np.corrcoef(net.w_in[present], w[present])[0, 1])
            c_first = float(out["w_correlation"][1])  # weights after the first presentation against w
            out["start_check"] = np.array([c_first, c_trained])
            if 1 - c_trained > 1e-4 and 1 - c_first > 0.5 * (1 - c_trained):
                raise RuntimeError(f"{condition}: the run did not start from the weights it was given "
                                   f"(after one presentation r = {c_first:.4f} with them, r = {c_trained:.4f} "
                                   "between them and the trained weights)")
        out["start_presentation"] = np.array(start)
        out["ads_state_set"] = np.array(bool(fired))
        for k, v in info.items():
            out[k] = np.array(v)
        return out

    tick = time.perf_counter()
    result, loaded = tn.cached(path, key, compute, rerun=rerun and simulate)
    return result, loaded, time.perf_counter() - tick


def segment_accuracy(tn, exp, mode, network, condition, result, start, cache, *, simulate=True, rerun=False):
    """Test accuracy every acc_every_s within a segment (frozen weights of each snapshot)."""
    pres_s = _pres_s(exp)
    every = int(round(MODES[mode]["acc_every_s"] / pres_s))
    n = len(result["E_counts"])
    points = {f"{(start + b) * pres_s:g} s": b for b in range(every, n + 1, every)}
    key = tn.settings_key("segment-accuracy/v1", condition, exp.test_ids.tolist(), points,
                          result["input_sha"].tolist(), float(result["w_mean"][-1]))
    t0, t1 = start * pres_s, (start + n) * pres_s
    path = cache / network / f"accuracy_{condition}__{t0:g}-{t1:g}s.npz"

    def compute():
        if not simulate:
            _guard(path)()
        return tn.accuracy_points(exp.nets[network], result, points, exp.test_x, exp.test_y,
                                  cache / "scratch", trained=None, tag=f"{condition}_{t0:g}s")

    pred, _ = tn.cached(path, key, compute, rerun=rerun and simulate)
    return points, pred


def variant_parts(tn, exp, mode, plan, network, variant, until, cache, *, simulate=False, rerun=False, log=None):
    """0-50 s from part 4's cache, then the segments to ``until`` (if the variant is continued).

    until=None (analysis): every segment that is saved, up to the first one that is not.
    """
    condition = VARIANTS[variant][0]
    new = variant in NEW or mode == "smoke"  # part 4's own runs are only loaded (smoke: cheap, may be made)
    first, loaded, seconds = part4_run(tn, exp, network, condition, simulate=simulate and new)
    if log is not None:
        log.append(dict(variant=variant, part=f"0-{exp.duration_s:g} s", loaded=bool(loaded), minutes=seconds / 60))
    parts = [first]
    if variant not in RUN:
        return parts
    params = tn.condition_params(exp, network, condition) if condition != "frozen" else None
    goals = part4_goals(tn, exp, network) if tn.CONDITIONS[condition].get("homeostasis") else None
    for start, stop in segments(mode, exp, MODES[mode]["ends"][-1] if until is None else until):
        try:
            seg, loaded, seconds = run_segment(tn, exp, mode, plan, network, condition, params, goals, parts, start,
                                               stop, cache, simulate=simulate, rerun=rerun)
            if until is None and condition != "frozen":  # analysis: a segment counts once its accuracy is saved too
                segment_accuracy(tn, exp, mode, network, condition, seg, start, cache, simulate=False)
        except FileNotFoundError:
            if until is None:
                break
            raise
        if log is not None:
            pres_s = _pres_s(exp)
            log.append(dict(variant=variant, part=f"{start * pres_s:g}-{stop * pres_s:g} s", loaded=bool(loaded), minutes=seconds / 60,
                            ms_per_step=float(seg["ms_per_step"])))
        parts.append(seg)
    return parts


def _job(job):
    mode, network, variant, threads, until, rerun = job
    import torch

    torch.set_num_threads(threads)
    tn, exp, plan = setup(mode)
    cache = cache_dir(mode)
    log = []
    parts = variant_parts(tn, exp, mode, plan, network, variant, until, cache, simulate=True, rerun=rerun, log=log)
    condition = VARIANTS[variant][0]
    tick = time.perf_counter()
    if condition != "frozen":
        part4_accuracy(tn, exp, network, condition, parts[0], simulate=variant in NEW or mode == "smoke")
        for part in parts[1:]:
            segment_accuracy(tn, exp, mode, network, condition, part, int(part["start_presentation"]), cache,
                             simulate=True, rerun=rerun)
    return dict(network=network, variant=variant, log=log, accuracy_minutes=(time.perf_counter() - tick) / 60)


def cache_dir(mode):
    return OUT / "cache" / ("smoke" if mode == "smoke" else "full")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _concat_blocks(ms, parts, pops):
    out = {}
    for part in parts:
        m = ms.stream_measures(part, r4.SIZES, block_presentations=5)
        for pop in pops:
            for k in BLOCK_KEYS:
                if k in m.get(pop, {}):
                    out.setdefault(f"block_{pop}_{k}", []).append(np.asarray(m[pop][k], dtype=float))
        for pop in pops:
            if "isi_histogram" in m.get(pop, {}):
                out.setdefault(f"block_{pop}_isi_histogram", []).append(np.asarray(m[pop]["isi_histogram"], dtype=float))
        if "cycles" in m:
            out.setdefault("block_participation", []).append(np.asarray(m["cycles"]["participation"], dtype=float))
            out.setdefault("block_cycle_rate_hz", []).append(np.asarray(m["cycles"]["cycle_rate_hz"], dtype=float))
    return {k: np.concatenate(v) for k, v in out.items()}


def _snapshots(parts, part4_snaps, pres_s):
    """(time s, weights) of every saved snapshot: part 4's, then each segment's (not its first)."""
    out = [(b * pres_s, parts[0][f"w_snapshot_{b:03d}"]) for b in part4_snaps if f"w_snapshot_{b:03d}" in parts[0]]
    for part in parts[1:]:
        start = int(part["start_presentation"])
        for b in part["snapshot_at"][1:]:
            out.append(((start + int(b)) * pres_s, part[f"w_snapshot_{int(b):03d}"]))
    return out


def _jump(rate, parts, pres_s):
    """E rate in the 1 s after each restart minus the 1 s before (Hz)."""
    k = int(round(1 / pres_s))
    out, start = [], 0
    for part in parts[:-1]:
        start += len(part["E_counts"])
        out.append(float(rate[start : start + k].mean() - rate[start - k : start].mean()))
    return out


def analyse(mode, network, variants):
    """Every variant's saved runs, stitched (and the frozen network's activity)."""
    import measures as ms

    tn, exp, plan = setup(mode)
    cache = cache_dir(mode)
    net = exp.nets[network]
    trained = net.w_in.astype(np.float64)
    w_star = float(exp.params[network]["w_star_us"])
    pres_s = net.proto["presentation_ms"] / 1000
    goals = part4_goals(tn, exp, network)
    try:  # the synapses that saw spike pairs: those Gütig's 50-s run changed
        ref, _, _ = part4_run(tn, exp, network, "gutig")
        last = f"w_snapshot_{len(ref['E_counts']):03d}"
        active = (trained > 0) & (ref[last] != ref["w_snapshot_000"])
        reference = "gutig (0-50 s)"
    except FileNotFoundError:
        active, reference = trained > 0, "all existing synapses"
    x0 = trained[active] / w_star
    groups = {g: (x0 >= lo) & (x0 < hi) for g, (lo, hi) in GROUPS.items()}
    record = list(RECORD_S[mode])
    rng = np.random.default_rng(0)  # the tracked synapses: TRACKED_PER_GROUP per group, flat indices into X->E
    flat = np.flatnonzero(active)
    tracked = np.concatenate([rng.choice(flat[m], min(TRACKED_PER_GROUP, int(m.sum())), replace=False)
                              for m in groups.values()])
    tracked_group = np.concatenate([np.full(min(TRACKED_PER_GROUP, int(m.sum())), i)
                                    for i, m in enumerate(groups.values())])
    arrays = dict(weight_edges_log=tn.HIST_EDGES, goals_hz=goals, tracked_index=tracked, tracked_group=tracked_group,
                  tracked_w0=trained.ravel()[tracked] / w_star)
    meta = dict(network=network, mode=mode, w_star_us=w_star, part4_s=exp.duration_s,
                presentation_s=pres_s, active_synapses=int(active.sum()), active_reference=reference,
                group_share={g: float(m.mean()) for g, m in groups.items()},
                groups={g: list(map(float, b)) for g, b in GROUPS.items()}, test_images=int(len(exp.test_y)),
                tracked_groups=list(GROUPS),
                variants={}, skipped=[])
    weights_dir = OUT / ("weights_smoke" if mode == "smoke" else "weights")
    weights_dir.mkdir(parents=True, exist_ok=True)
    frozen_parts = variant_parts(tn, exp, mode, plan, network, "frozen", None, cache)
    for variant in ("frozen", *variants):
        condition, _, lam = VARIANTS[variant]
        try:
            parts = frozen_parts if variant == "frozen" else variant_parts(tn, exp, mode, plan, network, variant, None, cache)
        except FileNotFoundError as err:
            meta["skipped"].append(f"{variant}: {err}")
            print(f"  {variant}: skipped ({err})", flush=True)
            continue
        key = f"{variant}__"
        if len(parts) > len(frozen_parts):
            raise ValueError(f"{variant} runs longer than the frozen network; run the frozen network as long")
        for i, part in enumerate(parts[1:], start=1):  # same input spikes as the frozen network
            if not np.array_equal(part["input_sha"], frozen_parts[i]["input_sha"]):
                raise ValueError(f"{variant}: segment {i} saw other input spikes than the frozen network")
        rate = {p: np.concatenate([ms.presentation_rates(part, r4.SIZES)[p] for part in parts]) for p in net.pops}
        for p, r in rate.items():
            arrays[key + f"rate_{p}"] = r
        for k, v in _concat_blocks(ms, parts, net.pops).items():
            arrays[key + k] = v
        per_cell = np.concatenate([part["per_cell_E"] for part in parts]).astype(np.float64)
        k5 = int(round((5 if mode == "full" else 1) / pres_s))  # 5-s windows (smoke: 1 s)
        n5 = len(per_cell) // k5
        rate5 = per_cell[: n5 * k5].reshape(n5, k5, -1).sum(axis=1) / (k5 * pres_s)
        arrays[key + "cell_rate_error"] = np.abs(rate5 - goals).mean(axis=1) / goals.mean()
        info = dict(condition=condition, lam_factor=lam, end_s=len(per_cell) * pres_s,
                    continued=variant in RUN, label=tn.CONDITIONS[condition]["label"],
                    restart_jump_E_hz=_jump(rate["E"], parts, pres_s),
                    restarts_s=list(np.cumsum([len(q["E_counts"]) for q in parts[:-1]]) * pres_s))
        if variant == "frozen":
            meta["variants"][variant] = info
            continue
        # accuracy: part 4's points (every 5 s), then every acc_every_s
        pred = part4_accuracy(tn, exp, network, condition, parts[0])
        t = [b * pres_s for b in exp.points.values()]
        acc = [100.0 * float(np.mean(pred[p] == exp.test_y)) for p in exp.points]
        digit = [[100.0 * float(np.mean(pred[p][exp.test_y == d] == d)) for d in range(10)] for p in exp.points]
        for part in parts[1:]:
            points, pred = segment_accuracy(tn, exp, mode, network, condition, part, int(part["start_presentation"]), cache,
                                            simulate=False)
            for name, b in points.items():
                t.append((int(part["start_presentation"]) + b) * pres_s)
                acc.append(100.0 * float(np.mean(pred[name] == exp.test_y)))
                digit.append([100.0 * float(np.mean(pred[name][exp.test_y == d] == d)) for d in range(10)])
        arrays[key + "acc_t_s"] = np.array(t)
        arrays[key + "acc"] = np.array(acc)
        arrays[key + "acc_per_digit"] = np.array(digit)
        # weights: distribution, and the change from the trained weights split into pull, shift, scatter
        snaps = _snapshots(parts, exp.settings["snapshots"], pres_s)
        stats, split, gmean = [], [], {g: [] for g in GROUPS}
        for _, w in snaps:
            w = w.astype(np.float64)
            stats.append(r4.weight_stats(w, trained, tn.HIST_EDGES))
            split.append(sm.pull_and_scatter(trained[active], w[active], w_star))
            dw = (w[active] - trained[active]) / w_star
            for g, mask in groups.items():
                gmean[g].append(float(dw[mask].mean()) if mask.any() else np.nan)
        arrays[key + "snap_t_s"] = np.array([s for s, _ in snaps])
        arrays[key + "tracked_w"] = np.stack([np.asarray(w).ravel()[tracked] / w_star for _, w in snaps]).astype(np.float32)
        # speed of the weights: mean |change| between snapshots, in w* per s (falls to a floor once settled)
        step = [np.nan]
        for (t_a, w_a), (t_b, w_b) in zip(snaps[:-1], snaps[1:]):
            d = np.abs(w_b[active].astype(np.float64) - w_a[active].astype(np.float64)).mean() / w_star
            step.append(d / (t_b - t_a))
        arrays[key + "w_speed"] = np.array(step)
        for k in stats[0]:
            arrays[key + f"w_{k}"] = np.array([s[k] for s in stats])
        for k in ("b", "a", "corr", "scatter", "distance"):
            arrays[key + f"pull_{k}"] = np.array([s[k] for s in split])
        for g in GROUPS:
            arrays[key + f"group_{g}"] = np.array(gmean[g])
        saved = {"w_0s": trained.astype(np.float32)}
        for s_, w in snaps:
            if any(abs(s_ - r) < 1e-9 for r in record) or s_ == snaps[-1][0]:
                saved[f"w_{s_:g}s"] = np.asarray(w, dtype=np.float32)
        np.savez_compressed(weights_dir / f"{network}__{variant}.npz", **saved)
        cp = tn.condition_params(exp, network, condition)
        info.update(accuracy=acc, gutig=cp.get("gutig") if "gutig" in variant else None,
                    vanrossum=cp.get("vanrossum") if variant.startswith("vr") else None,
                    scaling=cp.get("scaling") if tn.CONDITIONS[condition].get("homeostasis") else None,
                    ads_state_set=[bool(p["ads_state_set"]) for p in parts[1:] if "ads_state_set" in p],
                    sensor_rebuild_max_hz=[float(p["sensor_rebuild_max_hz"]) for p in parts[1:]
                                           if "sensor_rebuild_max_hz" in p],
                    weights_kept_s=sorted(float(k[2:-1]) for k in saved))
        meta["variants"][variant] = info
        print(f"  {network} {variant:16s} to {info['end_s']:5.0f} s (x{lam:g}): accuracy {acc[0]:.1f} -> {acc[-1]:.1f} % | "
              f"pull b {split[-1]['b']:+.2f}, scatter {100 * split[-1]['scatter']:.0f} % of w*, "
              f"cell-rate error {arrays[key + 'cell_rate_error'][-1]:.2f}", flush=True)
    return arrays, meta


def check_weights(tn, exp, networks):
    """Every matrix the networks use against the exp022 rate-penalty export (final epoch)."""
    import torch

    out = {}
    for network in networks:
        net = exp.nets[network]
        path = EXPORT / net.spec["cell"] / "weights_final.pth"
        if not path.exists():
            out[network] = f"export not found ({path}); not checked"
            continue
        ref = torch.load(path, map_location="cpu", weights_only=True)
        same = all(torch.equal(value.float(), ref[tn.MAPPING[name]].clamp_min(0).float())
                   for name, value in net.parameters.items())
        out[network] = "identical" if same else "DIFFERENT"
    return out


def preflight(mode, networks):
    """Load part 4's full-length runs that part 7 continues or reads (simulates nothing).

    Returns ({network: found}, {network: [(variant, error)]}). A missing continued run stops part 7
    before anything is simulated: it would otherwise have to be run again, which part 7 never does.
    """
    tn, exp, _ = setup(mode)
    found, missing = {}, {}
    for network in networks:
        found[network], missing[network] = [], []
        for variant in CONTINUED + READ_ONLY:
            condition = VARIANTS[variant][0]
            try:
                result, _, _ = part4_run(tn, exp, network, condition)
                if condition != "frozen":
                    part4_accuracy(tn, exp, network, condition, result)
                found[network].append(variant)
            except FileNotFoundError as err:
                missing[network].append((variant, str(err)))
    return found, missing, check_weights(tn, exp, networks)


def plan_jobs(mode, networks, chosen, until_arg):
    """(network, variant, end s) of every run to make, PING's first, the longest first within a network."""
    cfg = MODES[mode]
    jobs = []
    for network in networks:
        ends = {}
        for v in chosen:
            end = until_arg or cfg["until"][network][v]
            if end != cfg["a_s"] and end not in cfg["ends"]:
                sys.exit(f"--until must be {cfg['a_s']} or one of {cfg['ends']} s")
            if v in CONTINUED and end == cfg["a_s"]:
                continue  # saved by part 4 and settled: nothing to run
            ends[v] = end
        if not ends:
            continue
        if max(ends.values()) > cfg["a_s"]:
            ends["frozen"] = max(ends.values())  # the reference runs as long as the longest run
        steps = {v: e - (cfg["a_s"] if v in CONTINUED else 0) for v, e in ends.items()}
        jobs += [(network, v, ends[v]) for v in sorted(ends, key=lambda v: -steps[v])]
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--networks", nargs="+", choices=list(NETWORKS), default=list(NETWORKS))
    parser.add_argument("--variants", nargs="+", choices=[v for v in RUN if v != "frozen"],
                        default=[v for v in RUN if v != "frozen"],
                        help="runs to make (the frozen reference is added as needed)")
    parser.add_argument("--until", type=int, default=None,
                        help="end (s) of every run chosen with --variants: 50 (0-50 s only), 200, 300, ..., 600 "
                             "(default: the per-network lengths in MODES)")
    parser.add_argument("--workers", type=int, default=None, help="runs side by side (default: up to 6)")
    parser.add_argument("--threads", type=int, default=0, help="torch threads per run (default: cores / workers)")
    parser.add_argument("--smoke", action="store_true", help="2 s + 2-4 s, 64 test images: checks the pipeline")
    parser.add_argument("--rerun", action="store_true", help="simulate the segments again (never part 4's runs)")
    args = parser.parse_args()
    mode = "smoke" if args.smoke else "full"
    networks = [n for n in NETWORKS if n in args.networks]
    chosen = [v for v in RUN if v in args.variants]
    jobs = plan_jobs(mode, networks, chosen, args.until)
    workers = args.workers or max(1, min(len(jobs), 6))
    threads = args.threads or max(1, (os.cpu_count() or 1) // workers)
    started = time.perf_counter()
    print(f"part 7 ({mode}): {len(jobs)} runs, {workers} side by side, {threads} threads each", flush=True)
    for network, v, end in jobs:
        print(f"  {network} {v:16s} to {end} s", flush=True)
    print("part 4's saved 0-50 s runs (loaded, not run) and the trained weights:", flush=True)
    found, missing, weights = preflight("full", networks)
    stop = False
    for network in networks:
        print(f"  {network}: weights {weights[network]} to the exp022 rate-penalty export (rt25hz, seed 42, final epoch); "
              f"part 4 runs found: {', '.join(found[network])}", flush=True)
        for variant, err in missing[network]:
            print(f"  MISSING {network} {variant}: {err}", flush=True)
        stop |= any(v in CONTINUED for v, _ in missing[network]) or weights[network] == "DIFFERENT"
    if stop:
        sys.exit("part 7 stops before simulating anything (see above).")
    rows, failed, finished = [], [], set()
    left = {n: sum(1 for j in jobs if j[0] == n) for n in networks}

    def finish(network):
        print(f"analysis of {network} (loads everything; simulates nothing):", flush=True)
        arrays, meta = analyse(mode, network, [v for v in RUN if v != "frozen"] + list(READ_ONLY))
        meta["runs"] = [r for r in rows if r["network"] == network]
        meta["failed"] = [r for r in failed if r["network"] == network]
        meta["weights_check"] = weights[network]
        meta["saved"] = time.strftime("%Y-%m-%d %H:%M:%S")
        out = OUT / "smoke" if mode == "smoke" else OUT
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"{network}.npz", **arrays)
        (out / f"{network}.json").write_text(json.dumps(meta, indent=1, default=float))
        print(f"saved {out / network}.npz ({(time.perf_counter() - started) / 60:.1f} min since the start)", flush=True)
        finished.add(network)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_job, (mode, network, v, threads, end, args.rerun)): (network, v)
                   for network, v, end in jobs}
        for f in as_completed(futures):
            network, variant = futures[f]
            try:
                r = f.result()
            except Exception as err:  # one failed run must not lose the others
                failed.append(dict(network=network, variant=variant, error=repr(err)))
                print(f"  FAILED {network} {variant}: {err!r}", flush=True)
            else:
                rows.append(r)
                for e in r["log"]:
                    what = "loaded" if e["loaded"] else f"simulated in {e['minutes']:.1f} min"
                    extra = f" ({e['ms_per_step']:.2f} ms/step)" if "ms_per_step" in e and not e["loaded"] else ""
                    print(f"  {network} {variant:16s} {e['part']:12s} {what}{extra}", flush=True)
                print(f"  {network} {variant:16s} accuracy tests {r['accuracy_minutes']:.1f} min", flush=True)
            left[network] -= 1
            if left[network] == 0:  # this network's runs are done: its summary is written at once
                try:
                    finish(network)
                except Exception as err:
                    finished.add(network)
                    print(f"  analysis of {network} FAILED: {err!r}", flush=True)
    for network in networks:
        if network not in finished:
            try:
                finish(network)
            except Exception as err:
                print(f"  analysis of {network} FAILED: {err!r}", flush=True)
    print(f"done in {(time.perf_counter() - started) / 60:.1f} min"
          + (f"; {len(failed)} runs failed (see above)" if failed else "") + ".", flush=True)


if __name__ == "__main__":
    main()
