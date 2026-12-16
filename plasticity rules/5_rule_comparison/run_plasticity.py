"""Part 5 — 200 s of plasticity in the trained PING, COBA and COBA + inhibition networks, every variant of parameters.py.

What runs (parameters.RUN; the frozen network is the reference and always runs too). Since the matching (11 Dec 2026) every rule
runs in the universal form (All-to-All, Bi & Poo's 16.8 / 33.7 ms window, the matched window at the target;
plasticity_matching.ipynb), so nothing is taken from part 7 any more (its van Rossum ran nearest spike with 20 ms;
REUSE_PART7 is empty) and ADS runs x10 (the x100 runs are kept in data/5_rule_comparison/runs/archive_ads_x100_2026-12-11/).
    vr__w_star, vr_ads__w_star, gutig__w_star       van Rossum (no noise) +- ADS x10, Gütig; equilibrium at w*
    triplet_hip__w_star, triplet_vis__w_star        the triplet rule, hippocampal and visual-cortex fits, sliding
                                                    threshold; step size from w*
    vr__w_info, vr_ads__w_info, gutig__w_info       the same three with their equilibrium at w_info
    triplet_hip__w_info                             optional (--variants): the triplet rule has no weight equilibrium
    calcium_fit, calcium_rates                      appendix (Graupner & Brunel): runs done; not run by default,
                                                    their saved runs stay in each network's record
in PING, COBA and COBA + inhibition: 8 plastic runs + 1 frozen per network, 200 s each (1000 presentations of 200 ms).

COBA + inhibition (coba_inh, 15 Dec 2026): exp171's student, X -> E <- artificial Poisson inhibition fitted per
presentation to the trained PING network's inhibition on the same input spikes (common/artificial_inhibition.py; the
snnlab port reproduces 5_rule_comparison/networks.py spike for spike). Its ADS / triplet goals and its w_info need its
own frozen run, so before any of its plastic runs ``prepare`` makes (once; then loaded):
    1. the PING teacher on every presentation of the stream (q_j, lambda_j per presentation; ~minutes)
    2. the frozen COBA + inhibition network's first 50 s (full mode; also before a smoke run): the goals
    3. the trained network's test (every network): the 0-s accuracy, and for COBA + inhibition the teacher on the
       test images, so parallel jobs never compute (and write) the same file at once
--prepare runs only this (the first job on a cluster; cluster/README.md).

How (the same as part 7, so the records compare like with like)
    - the stream: part 7's (part 4's 250 presentations, then new images, 25 per digit, none repeated);
      the same Poisson input spikes in every variant (seeded per presentation)
    - 50-s segments, each saved when done. A segment starts from the weights (and ADS sensor) saved at
      the end of the one before; neurons, conductances and STDP traces restart at rest, in every
      variant and in the frozen network alike. An interrupted run loses at most one segment.
    - ADS goals: each E cell's rate in the frozen network's first 50 s (data_io.load_ads_goals); the triplet
      rule's sliding threshold has the same goals. Both sensors are rebuilt from the spikes at every restart.
    - the rules: rules.network_plasticity (common/network_rules.py, common/triplet_rule.py, common/calcium_rule.py)
    - accuracy: the frozen weights of each snapshot on part 7's 500 test images, every 5 s to 50 s,
      then every 25 s. The stream saves X -> E at each test time; the test is a separate simulation of
      those weights with no plasticity (common/trained_networks.evaluate), every image from rest, the
      same Poisson test spikes every time; the stream itself goes on from where it was (the test does
      not touch its state). Decision: argmax of the class scores (time mean of each readout unit's
      pre-reset voltage, exp022's mem-mean readout), not the readout spike count.
    - confidence (15 Dec 2026), stored with the accuracy at every test time, per test image: the class
      scores [10], the readout spike counts [10], and from them (trained_networks.confidence)
      spike_share = true class's readout spikes / all readout spikes, score_share = true class's
      score / sum of scores, score_margin = (true score - best other) / true score.

What is recorded (data/5_rule_comparison/runs/)
    cache/<mode>/<network>/<variant>__<a>-<b>s.npz   every segment in full: E and I spike times and cells,
        per-cell E counts per presentation, readout scores, weight summaries after every presentation,
        the X -> E matrix every 5 s to 50 s and every 10 s after, the ADS sensor
    <network>.npz / .json   every variant stitched over 0-200 s (keys '<variant>__<quantity>'):
        rate_E, rate_I per presentation; per 1 s: rate, rhythm contrast, spectral peak, ISI CV, ISI
        histogram, active fraction, PING cycles; each cell's rate against its ADS goal per 5 s;
        accuracy (and per digit), and per test image and test time the class scores, readout spike counts
        and the three confidence measures (keys acc_scores, acc_readout_counts, acc_pred, acc_spike_share,
        acc_score_share, acc_score_margin; means and medians over images acc_<measure>_mean / _median;
        'test_labels' once; the frozen network's own at 0 s as 'frozen__acc*'); at every snapshot: weight histograms and statistics, pull b / shift a /
        scatter (in units of w*), distance from the variant's target weight, the speed of the weights,
        weak / near / strong group means, 450 single synapses (the same in every variant)
    weights/<network>__<variant>.npz   X -> E at 0, 25, 50, 100, 150, 200 s (float32, uS)

From the repository root (--smoke takes minutes, plus ~15-30 min the first time for COBA + inhibition's prepare;
with && the full run starts only if it succeeded):

    caffeinate -i uv run python "plasticity rules/5_rule_comparison/run_plasticity.py" --smoke && \
    caffeinate -i uv run python "plasticity rules/5_rule_comparison/run_plasticity.py"

On a cluster: one job per (network, variant), generated by cluster/make_jobs.py (cluster/README.md):
    run_plasticity.py --prepare                                              once, first
    run_plasticity.py --networks N --variants V --only-listed --no-record   each run ("frozen" is a variant here)
        ... --until 100, then the same with --until 200                     a run split into parts (2-day limits)
    run_plasticity.py --summary-only                                         last: the records of every network

Runtime: 16 plastic runs x 2 million steps; part 7 ran ~11.5 ms per plastic step with 4-6 runs side by side,
so expect ~12-20 h for everything with 6 workers. --networks, --variants run a subset; a stopped run
restarts at the segment where it stopped (every saved segment is loaded, never simulated again).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_io as io  # noqa: E402

sys.path.insert(0, str(io.PART4_CODE))
sys.path.insert(0, str(io.COMMON))
import parameters as P  # noqa: E402
import rules  # noqa: E402

OUT = io.DATA / "runs"
MODES = {
    # r7: part 7's mode (stream, test images); seconds per run; segment length; snapshots and accuracy
    "full": dict(r7="full", seconds=200, segment_s=50, early_s=50, early_every_s=5, snap_every_s=10,
                 acc_every_s=25, record_s=(25, 50, 100, 150, 200), rate_window_s=5),
    "smoke": dict(r7="smoke", seconds=4, segment_s=2, early_s=2, early_every_s=1, snap_every_s=1,
                  acc_every_s=1, record_s=(1, 2, 3, 4), rate_window_s=1),
    # triplet_diagnostics.py's closed-loop runs (15 Dec 2026): 10 s in one segment, part 7's stream and 500 test
    # images, X -> E every 1 s, accuracy at 1, 2, 3, 4, 6, 8, 10 s; and its smoke test
    "diag": dict(r7="full", seconds=10, segment_s=10, early_s=4, early_every_s=1, snap_every_s=1,
                 acc_every_s=2, record_s=(1, 2, 4, 10), rate_window_s=1),
    "diag_smoke": dict(r7="smoke", seconds=2, segment_s=2, early_s=2, early_every_s=1, snap_every_s=1,
                       acc_every_s=1, record_s=(1, 2), rate_window_s=1),
}
GROUPS = {"weak": (0.0, 0.5), "near": (0.8, 1.25), "strong": (2.0, np.inf)}  # trained weight / w*
TRACKED_PER_GROUP = 150
BLOCK_PRESENTATIONS = 5  # 1-s blocks
REUSE_PART7 = {}  # part 5 variant -> part 7 variant; empty since the matching (11 Dec 2026) (part 7's van Rossum: nearest spike, 20 ms)


def triplet_sensor(history, goals, tau_r_ms, dt_ms, steps):
    """The triplet rule's sliding-threshold sensor after every step so far, from the E spikes of all segments (it is
    not in snnlab's checkpoint). Per cell: starts at the goal, decays by exp(-dt / tau_r_j) per step and jumps by
    1000 / tau_r_j Hz at each spike (common/triplet_rule.step); tau_r one value or one per cell. The update of
    part 7's sensor_state (ADS), with a time constant per cell."""
    s_parts, c_parts, offset = [], [], 0
    for part in history:
        s_parts.append(np.rint(part["E_time_ms"].astype(np.float64) / dt_ms).astype(np.int64) + offset)
        c_parts.append(part["E_cell"].astype(np.int64))
        offset += len(part["E_counts"]) * steps
    s, cell, n = np.concatenate(s_parts), np.concatenate(c_parts), offset
    goals = np.asarray(goals, dtype=np.float64)
    tau = np.broadcast_to(np.asarray(tau_r_ms, dtype=np.float64), goals.shape)
    log_d, gain = -dt_ms / tau, 1000.0 / tau
    return goals * np.exp(log_d * n) + np.bincount(cell, weights=gain[cell] * np.exp(log_d[cell] * (n - 1 - s)),
                                                    minlength=goals.size)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def setup(mode, networks=None):
    """Part 7's experiment: networks, test images and the 600-s stream (snnlab, the exp022 bank, MNIST).

    networks: the networks needed (default: all). COBA + inhibition is added to part 7's PING and COBA when asked
    for, with the PING teacher of every presentation of this mode's run attached (computed the first time)."""
    import run_7_steady_state as r7

    tn, exp, plan = r7.setup(MODES[mode]["r7"])
    if "coba_inh" in (io.NETWORKS if networks is None else networks):
        net = tn.load_network("coba_inh", cache_root(mode) / "scratch", teacher=exp.nets["ping"])
        n = int(round(MODES[mode]["seconds"] / pres_s_of(exp)))
        net.inhibition.attach_stream(plan, exp.pixels, n, tag=f"{mode}_{n}")
        exp.nets["coba_inh"] = net
    return r7, tn, exp, plan


def pres_s_of(exp):
    return next(iter(exp.nets.values())).proto["presentation_ms"] / 1000


def schedule(mode, pres_s):
    """Presentation boundaries of the accuracy tests and of the weight snapshots (whole run)."""
    cfg = MODES[mode]
    n = int(round(cfg["seconds"] / pres_s))
    to_b = lambda s: int(round(s / pres_s))  # noqa: E731
    early = to_b(cfg["early_s"])
    acc = set(range(to_b(cfg["early_every_s"]), early + 1, to_b(cfg["early_every_s"])))
    acc |= set(range(early + to_b(cfg["acc_every_s"]), n + 1, to_b(cfg["acc_every_s"]))) | {n}
    snaps = set(range(0, early + 1, to_b(cfg["early_every_s"]))) | set(range(early, n + 1, to_b(cfg["snap_every_s"])))
    snaps |= acc | {0, n}
    return sorted(acc), sorted(snaps)


def segments(mode, pres_s):
    cfg = MODES[mode]
    seg = int(round(cfg["segment_s"] / pres_s))
    n = int(round(cfg["seconds"] / pres_s))
    return [(a, min(a + seg, n)) for a in range(0, n, seg)]


def check_weights(exp, networks):
    """The networks must run on exactly the weights parameters.py derived its targets from."""
    out = {}
    for network in networks:
        a, b = exp.nets[network].w_in, P.trained(network)
        out[network] = "identical" if np.array_equal(a.astype(np.float32), b.astype(np.float32)) else "DIFFERENT"
    return out


def _sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    return h.hexdigest()[:16]


def cache_root(mode):
    return OUT / "cache" / mode


# ---------------------------------------------------------------------------
# One segment
# ---------------------------------------------------------------------------


def run_segment(r7, tn, exp, mode, plan, network, variant, params, goals, history, start, stop, *,
                simulate=True, rerun=False):
    """Presentations start..stop of one variant, continued from the end of ``history`` (a list of segments)."""
    net = exp.nets[network]
    proto = net.proto
    pres_s = proto["presentation_ms"] / 1000
    t0, t1 = start * pres_s, stop * pres_s
    _, snaps = schedule(mode, pres_s)
    local = tuple(b - start for b in snaps if start <= b <= stop)
    plastic = params["rule"] is not None
    w = None
    inject = None
    if plastic and history:
        last = history[-1]
        w = last[f"w_snapshot_{len(last['E_counts']):03d}"].astype(np.float64)
        if params["homeostasis"] == "cell":
            saved = last["sensor_hz"][-1].astype(np.float64)
            rate, integral = r7.sensor_state(history, goals, params["scaling"]["tau_rate_ms"], proto["dt_ms"],
                                             proto["steps"])
            miss = float(np.abs(rate - saved).max())
            if miss > 0.5:
                raise RuntimeError(f"the rebuilt ADS sensor misses the saved one by {miss:.2f} Hz")
            inject = dict(rate=saved, integral=integral)
    triplet_rate = None
    if plastic and params["rule"] == "triplet" and history:
        # the sliding threshold's sensor at the end of the last segment, rebuilt from every E spike so far (it is not
        # in snnlab's checkpoint); the same update as ADS's sensor, with the triplet rule's tau_r (per cell) and goals
        tp = params["triplet"]
        triplet_rate = triplet_sensor(history, tp["goals_hz"], tp["tau_r_ms"], proto["dt_ms"], proto["steps"])
    calcium_rho = None
    if plastic and params["rule"] == "calcium" and w is not None:
        # rho as it stood at the end of the last segment, from the weights: w0 = w_trained / (1 + (b - 1) rho0)
        ca = params["calcium"]
        s_ = ca["params"]["b"] - 1.0
        trained_w = net.w_in.astype(np.float64)
        w0 = trained_w / (1.0 + s_ * ca["rho0"])
        with np.errstate(divide="ignore", invalid="ignore"):
            calcium_rho = np.where(trained_w > 0, np.clip((w / w0 - 1.0) / s_, 0.0, 1.0), 0.0)
    key_parts = ["part5-segment/v1", net.spec["cell"], net.spec["checkpoint_sha256"], variant,
                 {k: v for k, v in params.items() if k != "label"},
                 None if goals is None else np.round(np.asarray(goals), 6).tolist(),
                 [item["image"] for item in plan[start:stop]], start, local,
                 None if w is None else _sha(w),
                 None if inject is None else _sha(inject["rate"], inject["integral"])]
    if plastic and params["rule"] == "calcium":
        # calcium only (every STDP key stays as it was): new runs from the trained weights at 0 s, rho carried
        # across the 50-s restarts. No calcium segment saved before this is used again.
        key_parts.append("calcium/v2: from the trained weights, rho carried across segments")
    key = tn.settings_key(*key_parts)
    root = cache_root(mode)
    path = root / network / f"{variant}__{t0:g}-{t1:g}s.npz"

    def compute():
        if not simulate:
            raise FileNotFoundError(f"{path} is not saved (or was saved with other settings)")
        if plastic:
            run_net = net if w is None else r7.resumed_net(tn, net, w, root / "scratch" / f"{network}_{variant}_{t0:g}s.pth")
            request = rules.network_plasticity(params, goals_hz=goals, seed=0, dt_ms=proto["dt_ms"])
        else:
            run_net, request = net, None
        calcium = plastic and params["rule"] == "calcium"
        triplet = plastic and params["rule"] == "triplet"
        if triplet:
            import triplet_rule  # the module rules.network_plasticity registered the rule from

            triplet_rule.INITIAL_RATE = triplet_rate
            triplet_rule.RESTORED = 0
        if calcium:
            import calcium_rule  # the module rules.network_plasticity registered the rule from

            calcium_rule.INITIAL_RHO, calcium_rule.INITIAL_WEIGHTS = (None, None) if w is None else (calcium_rho, w)
            calcium_rule.RESTORED = 0
        try:
            with r7.continued(tn, start, inject) as fired:
                out = tn.run_stream(run_net, plan[start:stop], exp.pixels, request, snapshots=local, noise_seed=None,
                                    label=f"{net.label} {variant} {t0:g}-{t1:g} s", index_offset=start)
        finally:
            if calcium:
                restored = calcium_rule.RESTORED
                calcium_rule.INITIAL_RHO = calcium_rule.INITIAL_WEIGHTS = None
            if triplet:
                restored = triplet_rule.RESTORED
                triplet_rule.INITIAL_RATE = None
        if triplet and triplet_rate is not None and restored < 1:
            raise RuntimeError(f"{variant}: the sliding threshold's sensor was not restored at {t0:g} s")
        if inject is not None and not fired:
            raise RuntimeError("ADS's state was not set at the start of the segment")
        if calcium:
            # 1. a continuation must have started from the restored rho (initialize also checked the weights)
            if w is not None and restored < 1:
                raise RuntimeError(f"{variant}: rho was not restored at {t0:g} s")
            # 2. every synapse stays within the rule's range, w0 ... b w0 = [1, b] / (1 + (b - 1) rho0) x trained,
            #    at every snapshot (the old restart bug left 15 % of PING's synapses outside it by 200 s)
            ca = params["calcium"]
            s_ = ca["params"]["b"] - 1.0
            lo, hi = 1.0 / (1.0 + s_ * ca["rho0"]), (1.0 + s_) / (1.0 + s_ * ca["rho0"])
            present = net.w_in > 0
            trained_w = net.w_in[present].astype(np.float64)
            ratios = [out[k][present].astype(np.float64) / trained_w for k in sorted(out) if k.startswith("w_snapshot_")]
            r_min, r_max = min(float(r.min()) for r in ratios), max(float(r.max()) for r in ratios)
            out["start_check"] = np.array([r_min, r_max, lo, hi, float(restored)])
            if r_min < lo * (1 - 1e-3) or r_max > hi * (1 + 1e-3):
                raise RuntimeError(f"{variant} {t0:g}-{t1:g} s: weights {r_min:.3f}-{r_max:.3f} x trained, "
                                   f"outside the rule's range {lo:.3f}-{hi:.3f}")
        elif w is not None:  # the segment must start from w, not from the trained weights
            present = w > 0
            c_trained = float(np.corrcoef(net.w_in[present], w[present])[0, 1])
            c_first = float(out["w_correlation"][1])
            out["start_check"] = np.array([c_first, c_trained])
            if 1 - c_trained > 1e-4 and 1 - c_first > 0.5 * (1 - c_trained):
                raise RuntimeError(f"{variant}: the segment did not start from the weights it was given")
        out["start_presentation"] = np.array(start)
        out["ads_state_set"] = np.array(bool(fired))
        return out

    tick = time.perf_counter()
    result, loaded = tn.cached(path, key, compute, rerun=rerun and simulate)
    return result, loaded, time.perf_counter() - tick


def trained_predictions(tn, exp, network, mode, *, simulate=True):
    """The trained network on the test images (computed once per network): dict(pred, scores, readout_counts)."""
    root = cache_root(mode)
    key = tn.settings_key("part5-trained/v2", exp.nets[network].spec["checkpoint_sha256"], exp.test_ids.tolist())
    path = root / network / "accuracy_trained.npz"

    def compute():
        if not simulate:
            raise FileNotFoundError(path)
        return tn.evaluate(exp.nets[network], exp.nets[network].w_in, exp.test_x, exp.test_y, root / "scratch",
                           tag="trained")

    result, _ = tn.cached(path, key, compute)
    return result


def segment_accuracy(tn, exp, mode, network, variant, result, start, *, simulate=True, rerun=False):
    """Accuracy at every test point inside one segment (the frozen weights of each snapshot)."""
    pres_s = pres_s_of(exp)
    acc, _ = schedule(mode, pres_s)
    n = len(result["E_counts"])
    points = {f"{b * pres_s:g} s": b - start for b in acc if start < b <= start + n}
    if start == 0:
        points = {"0 s": 0, **points}
    # v2 (15 Dec 2026): also the class scores and readout spike counts of every test image
    key = tn.settings_key("part5-accuracy/v2", variant, exp.test_ids.tolist(), points, result["input_sha"].tolist(),
                          float(result["w_mean"][-1]))
    t0, t1 = start * pres_s, (start + n) * pres_s
    path = cache_root(mode) / network / f"accuracy_{variant}__{t0:g}-{t1:g}s.npz"

    def compute():
        if not simulate:
            raise FileNotFoundError(path)
        trained = trained_predictions(tn, exp, network, mode)
        return tn.accuracy_points(exp.nets[network], result, points, exp.test_x, exp.test_y, cache_root(mode) / "scratch",
                                  trained=trained, tag=f"{variant}_{t0:g}s", full=True)

    pred, _ = tn.cached(path, key, compute, rerun=rerun and simulate)
    return points, pred


def variant_parts(r7, tn, exp, mode, plan, network, variant, *, simulate=False, rerun=False, log=None, until_s=None):
    """Every segment of one variant, in order. simulate=False: load only, up to the first one missing.

    until_s: only the segments that end by then (a cluster job that runs part of a run; the next job continues)."""
    params = P.variant_params(network, variant)
    goals = io.load_ads_goals(network) if params["homeostasis"] == "cell" else None
    parts = []
    for start, stop in segments(mode, pres_s_of(exp)):
        if until_s is not None and stop * pres_s_of(exp) > until_s + 1e-9:
            break
        try:
            seg, loaded, seconds = run_segment(r7, tn, exp, mode, plan, network, variant, params, goals, parts, start,
                                               stop, simulate=simulate, rerun=rerun)
        except FileNotFoundError:
            if simulate:
                raise
            break
        if log is not None:
            log.append(dict(part=f"{start * pres_s_of(exp):g}-{stop * pres_s_of(exp):g} s", loaded=bool(loaded),
                            minutes=seconds / 60, ms_per_step=float(seg["ms_per_step"])))
        parts.append(seg)
    return parts, params, goals


def reuse_check(r7, tn, exp, network, variant):
    """Part 7's run must have this variant's parameters exactly (rule, target, cap, pairing, no noise, ADS, goals)."""
    condition = r7.VARIANTS[REUSE_PART7[variant]][0]
    spec = tn.CONDITIONS[condition]
    mine = P.variant_params(network, variant)
    theirs = tn.condition_params(exp, network, condition)
    problems = []
    if spec.get("rule") != "vanrossum" or spec.get("noise"):
        problems.append(f"part 7's {condition} is not van Rossum without noise")
    for k in ("c_p_us", "c_d", "tau_ms", "w_max_us"):
        a, b = mine["vanrossum"][k], theirs["vanrossum"][k]
        if abs(a - b) > 1e-9 * max(abs(a), abs(b), 1.0):
            problems.append(f"{k}: {a} here, {b} in part 7")
    if mine["vanrossum"]["pairing"] != theirs["vanrossum"]["pairing"]:
        problems.append("pairing differs")
    if (spec.get("homeostasis") or "none") != mine["homeostasis"]:
        problems.append("homeostasis differs")
    if mine["homeostasis"] == "cell":
        for k in ("tau_rate_ms", "beta", "gamma", "apply_at"):
            if abs(mine["scaling"][k] - theirs["scaling"][k]) > 1e-12 * max(abs(mine["scaling"][k]), 1.0):
                problems.append(f"ADS {k} differs")
        if not np.allclose(io.load_ads_goals(network), r7.part4_goals(tn, exp, network), rtol=0, atol=1e-6):
            problems.append("ADS goals differ")
    if problems:
        raise RuntimeError(f"{network} {variant} cannot be taken from part 7: " + "; ".join(problems) + " (use --no-reuse)")
    return condition


def reused_parts(r7, tn, exp, plan, mode, network, variant, *, simulate=False, log=None):
    """Part 7's segments of the matching variant, 0 to MODES[mode]['seconds'] (simulates only what is missing)."""
    v7 = REUSE_PART7[variant]
    condition = reuse_check(r7, tn, exp, network, variant)
    until = MODES[mode]["seconds"] if simulate else None
    parts = r7.variant_parts(tn, exp, "full", plan, network, v7, until, r7.cache_dir("full"), simulate=simulate, log=log)
    n_max = int(round(MODES[mode]["seconds"] / pres_s_of(exp)))
    parts = [q for q in parts if int(q.get("start_presentation", 0)) < n_max]
    parts[0] = dict(parts[0], start_presentation=np.array(0))
    return parts, condition


def reused_accuracy(r7, tn, exp, network, condition, parts):
    """(time s, predictions) of part 4's tests (every 5 s to 50 s) and part 7's (every 25 s after)."""
    pres_s = pres_s_of(exp)
    out = []
    pred = r7.part4_accuracy(tn, exp, network, condition, parts[0])
    for name, b in exp.points.items():
        out.append((b * pres_s, pred[name]))
    for part in parts[1:]:
        start = int(part["start_presentation"])
        points, pred = r7.segment_accuracy(tn, exp, "full", network, condition, part, start, r7.cache_dir("full"), simulate=False)
        for name, b in points.items():
            out.append(((start + b) * pres_s, pred[name]))
    return out


def _job_reuse(job):
    mode, network, variant, threads, rerun, *_ = job
    import torch

    torch.set_num_threads(threads)
    r7, tn, exp, plan = setup(mode)
    log7 = []
    parts, condition = reused_parts(r7, tn, exp, plan, mode, network, variant, simulate=True, log=log7)
    tick = time.perf_counter()
    v7 = REUSE_PART7[variant]
    r7.part4_accuracy(tn, exp, network, condition, parts[0], simulate=v7 in r7.NEW)
    for part in parts[1:]:
        r7.segment_accuracy(tn, exp, "full", network, condition, part, int(part["start_presentation"]), r7.cache_dir("full"),
                            simulate=True)
    log = [dict(part=e["part"] + f" (part 7: {v7})", loaded=bool(e["loaded"]), minutes=float(e["minutes"]),
                ms_per_step=float(e.get("ms_per_step", 0.0))) for e in log7]
    return dict(network=network, variant=variant, log=log, accuracy_minutes=(time.perf_counter() - tick) / 60,
                reused=f"part 7: {v7}")


def _job(job):
    mode, network, variant, threads, rerun, *rest = job
    until_s = rest[0] if rest else None
    import torch

    torch.set_num_threads(threads)
    r7, tn, exp, plan = setup(mode, [network])
    log = []
    parts, params, _ = variant_parts(r7, tn, exp, mode, plan, network, variant, simulate=True, rerun=rerun, log=log,
                                     until_s=until_s)
    tick = time.perf_counter()
    trained_predictions(tn, exp, network, mode)  # the trained network's test (0 s; the frozen reference)
    if params["rule"] is not None:
        for part in parts:
            segment_accuracy(tn, exp, mode, network, variant, part, int(part["start_presentation"]), rerun=rerun)
    return dict(network=network, variant=variant, log=log, accuracy_minutes=(time.perf_counter() - tick) / 60)


# ---------------------------------------------------------------------------
# The record of one network: every variant stitched over the whole run
# ---------------------------------------------------------------------------


def summarise(mode, network, variants, reuse=True):
    import measures as ms
    import run_4_long as r4
    import speed_match as sm

    r7, tn, exp, plan = setup(mode, [network])
    cfg = MODES[mode]
    net = exp.nets[network]
    pres_s = pres_s_of(exp)
    trained = net.w_in.astype(np.float64)
    w_star = P.w_star(network)
    goals = io.load_ads_goals(network)
    active = (trained > 0) & (P.mean_pixel_rates() > 0)[:, None]  # existing synapses whose input ever fires
    x0 = trained[active] / w_star
    groups = {g: (x0 >= lo) & (x0 < hi) for g, (lo, hi) in GROUPS.items()}
    rng = np.random.default_rng(0)
    flat = np.flatnonzero(active)
    tracked = np.concatenate([rng.choice(flat[m], min(TRACKED_PER_GROUP, int(m.sum())), replace=False)
                              for m in groups.values()])
    tracked_group = np.concatenate([np.full(min(TRACKED_PER_GROUP, int(m.sum())), i) for i, m in enumerate(groups.values())])
    arrays = dict(weight_edges_log=tn.HIST_EDGES, goals_hz=goals, tracked_index=tracked, tracked_group=tracked_group,
                  tracked_w0=trained.ravel()[tracked] / w_star)
    meta = dict(network=network, mode=mode, w_star_us=w_star, w_info_us=P.w_info(network), window_ms=P.WINDOW_MS,
                presentation_s=pres_s, active_synapses=int(active.sum()), groups={g: list(map(float, b)) for g, b in GROUPS.items()},
                group_share={g: float(m.mean()) for g, m in groups.items()}, test_images=int(len(exp.test_y)),
                variants={}, skipped=[])
    if net.inhibition is not None:  # COBA + inhibition: the artificial inhibition of every presentation (stream)
        st = net.inhibition.stream
        meta["inhibition"] = dict(net.inhibition.fingerprint(), teacher_cell=net.inhibition.teacher.spec["cell"])
        arrays.update(inh_rate_hz=st["rate_hz"].mean(axis=1), inh_q_us=st["q_us"].mean(axis=1),
                      inh_mean_us=st["mu_us"].mean(axis=1), inh_sd_us=np.sqrt(st["var_us2"]).mean(axis=1),
                      inh_teacher_rate_E_hz=st["teacher_rate_E_hz"], inh_teacher_rate_I_hz=st["teacher_rate_I_hz"])
    frozen_parts, _, _ = variant_parts(r7, tn, exp, mode, plan, network, "frozen")
    for variant in ("frozen", *variants):
        try:
            done = _summarise_variant(r7, tn, exp, plan, mode, network, variant, reuse, frozen_parts, arrays, meta,
                                      ms, r4, sm, cfg, net, pres_s, trained, w_star, goals, active, groups, tracked)
        except FileNotFoundError as err:
            meta["skipped"].append(f"{variant}: {err}")
            print(f"  {network} {variant:16s} skipped (not all saved: {err})", flush=True)
    return arrays, meta


def _store_tests(tn, exp, arrays, key, tests):
    """Per test time: predictions, class scores, readout spike counts and the confidence measures.

    tests: [(time s, dict(pred, scores, readout_counts))], in time order. Writes '<variant>__acc_*' arrays
    ([T, N] or [T, N, 10]; N test images in exp.test_y's order, 'test_labels'), and the accuracy itself
    ('acc_t_s', 'acc', 'acc_per_digit'; the plastic variants overwrite these with the same values).
    """
    y = exp.test_y
    arrays["test_labels"] = np.asarray(y)
    t = np.array([w for w, _ in tests], dtype=np.float64)
    pred = np.stack([np.asarray(r["pred"]) for _, r in tests]).astype(np.int8)
    scores = np.stack([np.asarray(r["scores"]) for _, r in tests]).astype(np.float32)
    counts = np.stack([np.asarray(r["readout_counts"]) for _, r in tests]).astype(np.int32)
    arrays[key + "acc_t_s"] = t
    arrays[key + "acc"] = 100.0 * (pred == y).mean(axis=1)
    arrays[key + "acc_per_digit"] = np.array([[100.0 * float(np.mean(p[y == d] == d)) for d in range(10)] for p in pred])
    arrays[key + "acc_pred"] = pred
    arrays[key + "acc_scores"] = scores
    arrays[key + "acc_readout_counts"] = counts
    arrays[key + "acc_readout_total"] = counts.sum(axis=2)
    conf = [tn.confidence(s, c, y) for s, c in zip(scores, counts)]
    for m in ("spike_share", "score_share", "score_margin"):
        per = np.stack([c[m] for c in conf]).astype(np.float32)
        arrays[key + f"acc_{m}"] = per
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a test time with no wrong (or no right) image
            arrays[key + f"acc_{m}_mean"] = np.nanmean(per, axis=1)
            arrays[key + f"acc_{m}_median"] = np.nanmedian(per, axis=1)
            # the same over correctly and wrongly classified images only
            arrays[key + f"acc_{m}_mean_correct"] = np.array([np.nanmean(v[p == y]) if (p == y).any() else np.nan
                                                             for v, p in zip(per, pred)])
            arrays[key + f"acc_{m}_mean_wrong"] = np.array([np.nanmean(v[p != y]) if (p != y).any() else np.nan
                                                           for v, p in zip(per, pred)])
    arrays[key + "acc_silent_share"] = (counts.sum(axis=2) == 0).mean(axis=1)


def _summarise_variant(r7, tn, exp, plan, mode, network, variant, reuse, frozen_parts, arrays, meta,
                       ms, r4, sm, cfg, net, pres_s, trained, w_star, goals, active, groups, tracked):
    if True:
        reused = reuse and mode == "full" and variant in REUSE_PART7
        if variant == "frozen":
            parts, params = frozen_parts, P.variant_params(network, "frozen")
        elif reused:
            parts, condition7 = reused_parts(r7, tn, exp, plan, mode, network, variant)
            params = P.variant_params(network, variant)
        else:
            parts, params, _ = variant_parts(r7, tn, exp, mode, plan, network, variant)
        if not parts:
            meta["skipped"].append(variant)
            return False
        key = f"{variant}__"
        for i, part in enumerate(parts):
            if i < len(frozen_parts) and not np.array_equal(part["input_sha"], frozen_parts[i]["input_sha"]):
                raise ValueError(f"{variant}: segment {i} saw other input spikes than the frozen network")
        rate = {p: np.concatenate([ms.presentation_rates(part, io.SIZES)[p] for part in parts]) for p in net.pops}
        for p, r in rate.items():
            arrays[key + f"rate_{p}"] = r
        for k, v in r7._concat_blocks(ms, parts, net.pops).items():
            arrays[key + k] = v
        per_cell = np.concatenate([part["per_cell_E"] for part in parts]).astype(np.float64)
        kw = int(round(cfg["rate_window_s"] / pres_s))
        nw = len(per_cell) // kw
        rate_w = per_cell[: nw * kw].reshape(nw, kw, -1).sum(axis=1) / (kw * pres_s)
        arrays[key + "cell_rate_error"] = np.abs(rate_w - goals).mean(axis=1) / goals.mean()
        info = dict(label=params["label"], end_s=len(per_cell) * pres_s, params=params,
                    restart_jump_E_hz=r7._jump(rate["E"], parts, pres_s),
                    source=f"part 7 ({REUSE_PART7[variant]})" if reused else "part 5")
        if params["rule"] is None:
            # the frozen network's test (its weights never change): the trained evaluation, at 0 s
            try:
                trained_eval = trained_predictions(tn, exp, network, mode, simulate=False)
            except FileNotFoundError:
                trained_eval = None
            if trained_eval is not None:
                _store_tests(tn, exp, arrays, key, [(0.0, trained_eval)])
                info.update(accuracy=[float(arrays[key + "acc"][0])],
                            spike_share_mean=[float(arrays[key + "acc_spike_share_mean"][0])])
            meta["variants"][variant] = info
            return True
        t, acc, digit = [], [], []
        if reused:
            tests = reused_accuracy(r7, tn, exp, network, condition7, parts)
        else:
            tests, full = [], []
            for part in parts:
                points, res = segment_accuracy(tn, exp, mode, network, variant, part, int(part["start_presentation"]),
                                               simulate=False)
                for name, b in points.items():
                    when = (int(part["start_presentation"]) + b) * pres_s
                    tests.append((when, res[name]))
                    full.append((when, dict(pred=res[name], scores=res[name + "__scores"],
                                            readout_counts=res[name + "__readout_counts"])))
            _store_tests(tn, exp, arrays, key, full)
        for when, pred in tests:
            t.append(when)
            acc.append(100.0 * float(np.mean(pred == exp.test_y)))
            digit.append([100.0 * float(np.mean(pred[exp.test_y == d] == d)) for d in range(10)])
        arrays[key + "acc_t_s"], arrays[key + "acc"], arrays[key + "acc_per_digit"] = np.array(t), np.array(acc), np.array(digit)
        snaps = [(0.0, trained)]
        for part in parts:
            start = int(part["start_presentation"])
            for b in part["snapshot_at"]:
                if start + int(b) > 0:
                    snaps.append(((start + int(b)) * pres_s, part[f"w_snapshot_{int(b):03d}"]))
        snaps = list({round(s, 6): (s, w) for s, w in snaps}.values())  # a boundary saved twice counts once
        w_target = params.get("w_target_us", w_star)
        stats, split, gmean, to_target, step = [], [], {g: [] for g in GROUPS}, [], [np.nan]
        for i, (s, w) in enumerate(snaps):
            w = np.asarray(w, dtype=np.float64)
            stats.append(r4.weight_stats(w, trained, tn.HIST_EDGES))
            split.append(sm.pull_and_scatter(trained[active], w[active], w_star))
            to_target.append(float(np.abs(w[active] - w_target).mean() / w_target))
            dw = (w[active] - trained[active]) / w_star
            for g, m in groups.items():
                gmean[g].append(float(dw[m].mean()) if m.any() else np.nan)
            if i:
                s_prev, w_prev = snaps[i - 1]
                step.append(float(np.abs(w[active] - np.asarray(w_prev, np.float64)[active]).mean() / w_star / (s - s_prev)))
        arrays[key + "snap_t_s"] = np.array([s for s, _ in snaps])
        arrays[key + "tracked_w"] = np.stack([np.asarray(w).ravel()[tracked] / w_star for _, w in snaps]).astype(np.float32)
        arrays[key + "w_speed"] = np.array(step)
        arrays[key + "target_distance"] = np.array(to_target)
        for k in stats[0]:
            arrays[key + f"w_{k}"] = np.array([s_[k] for s_ in stats])
        for k in ("b", "a", "corr", "scatter", "distance"):
            arrays[key + f"pull_{k}"] = np.array([s_[k] for s_ in split])
        for g in GROUPS:
            arrays[key + f"group_{g}"] = np.array(gmean[g])
        keep = {s: w for s, w in snaps if any(abs(s - r) < 1e-9 for r in (0, *cfg["record_s"])) or s == snaps[-1][0]}
        io.save_weights(OUT / ("weights_smoke" if mode == "smoke" else "weights") / f"{network}__{variant}", keep)
        info.update(accuracy=acc, weights_kept_s=sorted(keep))
        if key + "acc_spike_share_mean" in arrays:
            info.update(spike_share_mean=arrays[key + "acc_spike_share_mean"].tolist(),
                        score_share_mean=arrays[key + "acc_score_share_mean"].tolist())
        meta["variants"][variant] = info
        print(f"  {network} {variant:16s} to {info['end_s']:5.0f} s: accuracy {acc[0]:.1f} -> {acc[-1]:.1f} % | "
              f"pull b {split[-1]['b']:+.2f} | distance from target {100 * to_target[-1]:.0f} %", flush=True)
        return True


# ---------------------------------------------------------------------------
# Before the runs: what every job of a network needs, made once
# ---------------------------------------------------------------------------


def prepare(mode, networks, *, threads=0):
    """Make (or load) what the runs of ``networks`` need before any of them starts; simulates only what is missing.

    COBA + inhibition: the PING teacher on the full stream, the frozen network's first 50 s (full mode, also for a
    smoke run: its goals), and the teacher on this mode's stream. Every network: the trained network's test in this
    mode (accuracy at 0 s; for COBA + inhibition also the teacher on the test images). Returns a log (list of dicts)."""
    import torch

    if threads:
        torch.set_num_threads(threads)
    log = []
    tick = time.perf_counter()
    if "coba_inh" in networks:
        r7, tn, exp, plan = setup("full", ["coba_inh"])  # the full stream's teacher (1000 presentations)
        first = segments("full", pres_s_of(exp))[0]
        seg, loaded, seconds = run_segment(r7, tn, exp, "full", plan, "coba_inh", "frozen",
                                           P.variant_params("coba_inh", "frozen"), None, [], *first)
        log.append(dict(what="COBA + inhibition: frozen 0-50 s (full; the goals)", loaded=bool(loaded), minutes=seconds / 60))
        goals = io.load_ads_goals("coba_inh")
        print(f"  COBA + inhibition goals: mean {goals.mean():.2f} Hz, {int((goals > P.ACTIVE_HZ).sum())} of "
              f"{goals.size} E cells above {P.ACTIVE_HZ:g} Hz", flush=True)
    r7, tn, exp, plan = setup(mode, networks)
    for network in networks:
        t0 = time.perf_counter()
        trained_predictions(tn, exp, network, mode)
        log.append(dict(what=f"{network}: the trained network's test ({mode})", minutes=(time.perf_counter() - t0) / 60))
    print(f"prepare ({mode}): done in {(time.perf_counter() - tick) / 60:.1f} min", flush=True)
    return log


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--networks", nargs="+", choices=list(io.NETWORKS), default=list(io.NETWORKS))
    parser.add_argument("--variants", nargs="+", choices=list(P.VARIANTS), default=list(P.RUN),
                        help="plastic variants (the frozen network always runs too, unless --only-listed)")
    parser.add_argument("--workers", type=int, default=None, help="runs side by side (default: up to 6)")
    parser.add_argument("--threads", type=int, default=0, help="torch threads per run (default: cores / workers)")
    parser.add_argument("--smoke", action="store_true", help="4 s in 2-s segments, 64 test images: checks the pipeline")
    parser.add_argument("--rerun", action="store_true", help="simulate the segments again")
    parser.add_argument("--summary-only", action="store_true", help="only stitch what is saved (simulates nothing)")
    parser.add_argument("--no-reuse", action="store_true", help="never take a run from part 7 (none is taken since the matching (11 Dec 2026): REUSE_PART7 is empty)")
    parser.add_argument("--prepare", action="store_true",
                        help="only make what the runs need first (COBA + inhibition's teacher and goals, the trained "
                             "networks' tests); the first job on a cluster")
    parser.add_argument("--only-listed", action="store_true",
                        help="run exactly --variants ('frozen' only if listed); one cluster job per run")
    parser.add_argument("--no-record", action="store_true",
                        help="do not build the networks' records at the end (cluster jobs; --summary-only does it)")
    parser.add_argument("--until", type=float, default=None,
                        help="simulate only up to this many seconds (a segment end, e.g. 100); a later call continues "
                             "from the last saved segment (cluster jobs split into parts)")
    args = parser.parse_args()
    mode = "smoke" if args.smoke else "full"
    networks = [n for n in io.NETWORKS if n in args.networks]
    variants = [v for v in P.VARIANTS if v in args.variants and v != "frozen"]
    run_frozen = not args.only_listed or "frozen" in args.variants
    if args.until is not None and mode != "full":  # a cluster job's part as a smoke test: the same share of the run
        seg_s = MODES[mode]["segment_s"]
        share = args.until / MODES["full"]["seconds"]
        args.until = max(seg_s, round(share * MODES[mode]["seconds"] / seg_s) * seg_s)
    if args.until is not None:
        seg_s = MODES[mode]["segment_s"]
        if not (0 < args.until <= MODES[mode]["seconds"]) or abs(args.until / seg_s - round(args.until / seg_s)) > 1e-9:
            sys.exit(f"--until must be a multiple of {seg_s:g} s up to {MODES[mode]['seconds']:g} s")
    started = time.perf_counter()

    if not args.summary_only:
        prepare_log = prepare(mode, networks, threads=args.threads)
        if args.prepare:
            P.assert_targets(networks=networks)
            for net in networks:
                print(f"  {io.LABELS[net]}: w* = {P.w_star(net):.7g} uS, w_info = {P.w_info(net):.7g} uS", flush=True)
            io.save_json(OUT / ("smoke" if mode == "smoke" else "") / "prepare.json",
                         dict(mode=mode, networks=networks, log=prepare_log,
                              targets={n: dict(w_star_us=P.w_star(n), w_info_us=P.w_info(n)) for n in networks},
                              saved=time.strftime("%Y-%m-%d %H:%M:%S")))
            return
    P.assert_targets(networks=networks)  # w* and w_info as in parameters.EXPECTED, or stop here
    print("part 5 parameters (parameters.py; w* and w_info checked against EXPECTED; None: not pinned yet):", flush=True)
    for net in networks:
        pinned = "" if P.EXPECTED[net]["w_info"] is not None else " (w_info not pinned in parameters.EXPECTED yet)"
        print(f"  {io.LABELS[net]}: w* = {P.w_star(net):.5f} uS, w_info = {P.w_info(net):.5f} uS "
              f"(window {P.WINDOW_MS:g} ms), largest trained weight {P.w_max_trained(net):.4f} uS{pinned}", flush=True)
    _, _, exp, _ = setup(mode, networks)
    weights = check_weights(exp, networks)
    for net in networks:
        print(f"  {net}: the network's X -> E weights are {weights[net]} to the ones parameters.py used", flush=True)
    if any(v == "DIFFERENT" for v in weights.values()):
        sys.exit("part 5 stops: the networks do not run on the weights the parameters were derived from.")

    reuse = mode == "full" and not args.no_reuse
    listed = (("frozen",) if run_frozen else ()) + tuple(variants)
    jobs = [] if args.summary_only else [(mode, net, v) for net in networks for v in listed]
    for m, net, v in jobs:
        where = f"taken from part 7 ({REUSE_PART7[v]}; missing segments simulated)" if reuse and v in REUSE_PART7 else "run here"
        print(f"  {io.LABELS[net]:17s} {v:20s} {where}", flush=True)
    workers = args.workers or max(1, min(len(jobs), 6))
    threads = args.threads or max(1, (os.cpu_count() or 1) // workers)
    upto = "" if args.until is None else f" (this call: up to {args.until:g} s)"
    print(f"part 5 ({mode}): {len(jobs)} runs of {MODES[mode]['seconds']} s{upto}, {workers} side by side, "
          f"{threads} threads each", flush=True)
    rows, failed = [], []
    left = {n: sum(1 for j in jobs if j[1] == n) for n in networks}
    done = set()

    def finish(network):
        if args.no_record:
            done.add(network)
            return
        print(f"record of {network} (loads everything; simulates nothing):", flush=True)
        arrays, meta = summarise(mode, network, [*P.RUN, *P.RUN_OPTIONAL, *P.RUN_APPENDIX], reuse=reuse)  # every variant saved so far
        meta["runs"] = [r for r in rows if r["network"] == network]
        meta["failed"] = [r for r in failed if r["network"] == network]
        meta["weights_check"] = weights[network]
        path = io.save_npz_json(OUT / ("smoke" if mode == "smoke" else "") / network, arrays, meta)
        print(f"saved {path} ({(time.perf_counter() - started) / 60:.1f} min since the start)", flush=True)
        done.add(network)

    if jobs:
        # 16 Dec 2026: "spawn", as on macOS. Linux's default "fork" copies this process after torch has started
        # its threads, and the copied worker froze for good on NIC5 (4 s of CPU in 12-17 h).
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(_job_reuse if (reuse and v in REUSE_PART7) else _job,
                                   (m, net, v, threads, args.rerun, args.until)): (net, v)
                       for m, net, v in jobs}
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
                        what = "loaded" if e["loaded"] else f"simulated in {e['minutes']:.1f} min ({e['ms_per_step']:.2f} ms/step)"
                        print(f"  {network} {variant:16s} {e['part']:10s} {what}", flush=True)
                left[network] -= 1
                if left[network] == 0:
                    try:
                        finish(network)
                    except Exception as err:
                        done.add(network)
                        print(f"  record of {network} FAILED: {err!r}", flush=True)
    for network in networks:
        if network not in done:
            try:
                finish(network)
            except Exception as err:
                print(f"  record of {network} FAILED: {err!r}", flush=True)
    print(f"done in {(time.perf_counter() - started) / 60:.1f} min" + (f"; {len(failed)} runs failed" if failed else ""),
          flush=True)
    if failed:
        sys.exit(f"{len(failed)} runs failed: " + ", ".join(f"{r['network']} {r['variant']}" for r in failed))


if __name__ == "__main__":
    main()
