"""Part 5 — why is the triplet rule so much more destructive than the others? Experiments to run (15 Dec 2026).

What prompted it (the smoke test, 4 s, 64 test images, one run each; rule_equations.pdf has the rules):
    triplet (hippocampal fit, w*):  PING  90.6 -> 15.6 %  (E rate +~25 %)
                                    COBA  93.8 -> 35.9 %  (E rate to ~85 Hz)
                                    COBA + inhibition  90.6 -> 20.3 %  (E rate to ~400 Hz)
    van Rossum + ADS, COBA + inhibition: 90.6 -> 85.9 %
    frozen rate gain d ln(rate) / d ln(X -> E drive): PING 0.41, COBA 0.96, COBA + inhibition 1.91: all below the
    gain of 3 that the sliding threshold's time constant was set for (parameters.triplet_tau_r), so its rate loop
    alone should be stable.

Candidate explanations, and the experiment that tests each:

H1  The A3+ balance is wrong in the network. Each cell's A3+ is set so that its input drive does not drift under
    INDEPENDENT Poisson firing at its goal rate (parameters.triplet_a3). In the network a pre spike makes a post spike
    more likely a few ms later (causal correlation; in PING also the gamma-locked synchrony), which adds
    pre-before-post pairs, and the triplet term rewards them more the more the cell fires.
    -> open-loop: the drift every rule WOULD cause, given the frozen network's real spikes (0-10 s), weights held
       fixed, against two controls: "shuffled", each cell's spikes moved to random times within each 200-ms
       presentation (same counts: rates and stimulus-driven covariation kept, millisecond timing removed), and
       "poisson", each cell firing as an independent Poisson process at its mean rate over the window (the balance's
       own assumption: its drift should be ~0 for every rule). real - shuffled = the drift from spike timing;
       shuffled - poisson = the drift from rates that change with the image (H1b). Exact for All-to-All, no
       simulation (a few minutes per network).
H1b The balance uses each cell's MEAN rate, but the triplet term grows with the post rate squared (o2 ~ rate), so
    rates that vary from image to image (or bursts) give net potentiation even without any timing (Jensen).
H2  Additive depression. The triplet rule's depression is additive (A2- does not scale with w, as in van Rossum's
    c_d w): weak synapses are pushed down as hard as strong ones, strong ones are not pulled back, so the trained
    weight pattern is reshaped fast (Song, Miller & Abbott 2000; van Rossum et al. 2000 for the contrast).
    -> open-loop: per weight group (weak / near w* / strong), and the correlation of each cell's drift with its
       trained weights, for every rule.
    -> closed-loop: "additive_pair" = pair STDP with the same matched window but additive on both sides (Gütig's
       form with mu = 0), against van Rossum (multiplicative depression) and the triplet rule.
H3  The triplet term itself (A3+ o2: potentiation that grows with the post rate) and the sliding threshold.
    -> closed-loop: triplet_hip_no_slide (p = 0), triplet_hip (as run), triplet_hip_fast_slide (tau_r 10x shorter:
       gain 30 instead of 3), against additive_pair (no triplet term).
H4  Speed. Every rule runs 10x faster than biology (K_STDP = 10); the triplet rule may reach a damaging state in
    seconds that the others reach later.
    -> closed-loop: triplet_hip_k1 (every amplitude / 10, tau_r x 10): at 10 s it has seen the rule time that
       triplet_hip has at 1 s.
H6  Nearly silent cells. A3+ is balanced at each cell's goal, raised to 1 Hz for cells that hardly fire in the
    frozen network (TRIPLET_GOAL_FLOOR_HZ); the balance makes A3+ grow as 1 / goal, so such a cell's synapses get a
    large potentiation whenever it does fire twice within tau_y, and its sliding threshold is slow (kappa small, tau_r
    up to 100 s). COBA has many such cells (312 of 1024 above 1 Hz), PING few (933), COBA + inhibition none.
    -> closed-loop records and open-loop tables split active (goal > 1 Hz) and silent cells.
H5  Is the damage a change of gain (every cell's drive up or down) or a loss of structure (which inputs a cell
    listens to)?
    -> renorm: the test accuracy of a run's weights (a) as they are, (b) with each cell's input drive sum_i w_ij r_i
       scaled back to its trained value (structure kept, gain undone), (c) the trained weights scaled to each
       cell's new drive (gain only, structure as trained).

Commands (from the repository root; results in data/5_rule_comparison/triplet_diagnostics/):

    uv run python "plasticity rules/5_rule_comparison/triplet_diagnostics.py" open-loop --networks ping coba coba_inh
    uv run python ".../triplet_diagnostics.py" closed-loop --networks coba --variants frozen additive_pair triplet_hip
    uv run python ".../triplet_diagnostics.py" renorm --networks coba --sources diag:triplet_hip diag:vr
    uv run python ".../triplet_diagnostics.py" renorm --networks ping --sources main:triplet_hip__w_star  (after the
        main runs: their kept weights at 25, 50, 100, 150, 200 s)
    uv run python ".../triplet_diagnostics.py" summary
    add --smoke to closed-loop and renorm for a 2-s pipeline check (64 test images)

Needs the prepare step of run_plasticity.py (COBA + inhibition's goals) and, for open-loop, each network's frozen
first 50 s (runs/cache/full/<network>/frozen__0-50s.npz). Cluster jobs: cluster/jobs_diagnostics/ (make_jobs.py).

Costs (one core, this container): open-loop ~1-3 min per network for 10 s of spikes; closed-loop ~25-30 ms per
plastic step = ~45 min per 10-s run, plus 7 tests of 500 images (~2-3 min each); renorm 3 tests per time point.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_io as io  # noqa: E402
import parameters as P  # noqa: E402
import run_plasticity as rp  # noqa: E402

OUT = io.DATA / "triplet_diagnostics"
GROUPS = rp.GROUPS  # trained weight / w*: weak < 0.5, near 0.8-1.25, strong > 2
OPEN_LOOP_RULES = ("vr__w_star", "gutig__w_star", "additive_pair", "triplet_hip__w_star", "triplet_vis__w_star")
DIAG_VARIANTS = {
    "frozen": "no plasticity (the reference for rates)",
    "vr": "van Rossum at w*, as in the main runs (multiplicative depression, no ADS)",
    "additive_pair": "pair STDP, the matched window at w*, additive potentiation AND depression (Gütig's form, mu = 0)",
    "triplet_hip": "the triplet rule, hippocampal fit, at w*, as in the main runs",
    "triplet_hip_no_slide": "the same without the sliding threshold (p = 0)",
    "triplet_hip_fast_slide": "the same with the sliding threshold 10x faster (tau_r = 1 / (30 kappa), >= 50 ms)",
    "triplet_hip_k1": "the same at the papers' speed: every amplitude / 10, tau_r x 10",
    "triplet_vis": "the triplet rule, visual-cortex fit, at w*, as in the main runs",
}
DEFAULT_DIAG = ("frozen", "vr", "additive_pair", "triplet_hip", "triplet_hip_no_slide", "triplet_hip_fast_slide",
                "triplet_hip_k1")


# ---------------------------------------------------------------------------
# The rules' parameters (from parameters.py; the diagnostics' own variants derived from them)
# ---------------------------------------------------------------------------


def additive_pair(network, target="w_star"):
    """Pair STDP with the matched window at the target, additive on both sides: Gütig's network rule with mu = 0,
    A+ = lam w_max = STDP_P w_t, A- = alpha lam w_max = STDP_D w_t; w_max = the triplet rule's cap (4 x the largest
    trained weight). Equal areas (A+ tau+ = A- tau-), so it does not drift under independent firing, at any weight."""
    w_t = P.target_weight(network, target)
    cap = P.VR_CAP * P.w_max_trained(network)
    g = dict(lam=P.STDP_P * w_t / cap, alpha=P.STDP_D / P.STDP_P, alpha_eff=P.STDP_D * P.TAU_MINUS_MS / (P.STDP_P * P.TAU_PLUS_MS),
             mu=0.0, tau_plus_ms=P.TAU_PLUS_MS, tau_minus_ms=P.TAU_MINUS_MS, w_max_us=cap, w_hat_target=w_t / cap,
             pairing=P.PAIRING, target=target, w_target_us=w_t)
    return dict(variant="diag_additive_pair", network=network, rule="gutig", homeostasis="none", existing_only=True,
                label=DIAG_VARIANTS["additive_pair"], target=target, w_target_us=w_t, gutig=g)


def diag_params(network, name):
    """The full parameter dict (as parameters.variant_params) of one diagnostic variant."""
    if name == "frozen":
        return P.variant_params(network, "frozen")
    if name == "vr":
        return P.variant_params(network, "vr__w_star")
    if name == "additive_pair":
        return additive_pair(network)
    if name == "triplet_vis":
        return P.variant_params(network, "triplet_vis__w_star")
    base = P.variant_params(network, "triplet_hip__w_star")
    out = copy.deepcopy(base)
    out["label"] = DIAG_VARIANTS[name]
    t = out["triplet"]
    if name == "triplet_hip":
        return base
    if name == "triplet_hip_no_slide":
        t["slide_p"] = 0.0
    elif name == "triplet_hip_fast_slide":
        fast = P.triplet(network, "w_star", kind="hip", slide=dict(gain=30.0))
        t["tau_r_ms"], t["slide_gain"] = fast["tau_r_ms"], fast["slide_gain"]
    elif name == "triplet_hip_k1":
        k = P.K_STDP
        for key in ("a2_plus_us", "a2_minus_us", "a3_minus_us"):
            t[key] = t[key] / k
        t["a3_plus_us"] = [a / k for a in t["a3_plus_us"]]
        lo, hi = P.TRIPLET_SLIDE["tau_r_min_ms"], P.TRIPLET_SLIDE["tau_r_max_ms"]
        t["tau_r_ms"] = [float(min(max(x * k, lo), hi)) for x in t["tau_r_ms"]]
        t["speed"] = "K_STDP = 1 (the papers' speed)"
    else:
        raise KeyError(name)
    return out


def open_loop_configs(network):
    """(name, kind, cfg) of every rule the open-loop drift is computed for."""
    import rules

    out = []
    for name in OPEN_LOOP_RULES:
        if name == "additive_pair":
            p = additive_pair(network)["gutig"]
            out.append((name, "pair", rules.gutig_stdp(p)))
            continue
        params = P.variant_params(network, name)
        if params["rule"] == "vanrossum":
            out.append((name, "pair", rules.vanrossum_stdp(params["vanrossum"])))
        elif params["rule"] == "gutig":
            out.append((name, "pair", rules.gutig_stdp(params["gutig"])))
        else:
            out.append((name, "triplet", params["triplet"]))
    return out


# ---------------------------------------------------------------------------
# H1, H2: the open-loop drift from the frozen network's spikes
# ---------------------------------------------------------------------------


def _trace(raster, tau_ms, dt_ms, zi):
    """All-to-All trace read at each step before that step's spikes (as the network rules read it):
    y[t] = a (y[t-1] + x[t-1]), a = exp(-dt / tau). raster [steps, n] float; zi: lfilter state [1, n]."""
    a = math.exp(-dt_ms / tau_ms)
    y, zf = lfilter([0.0, a], [1.0, -a], raster, axis=0, zi=zi)
    return y, zf


def _shuffled(raster, rng):
    """Each cell's spikes in one presentation moved to distinct random steps (same count per cell)."""
    steps, n = raster.shape
    out = np.zeros_like(raster)
    counts = raster.sum(axis=0).astype(int)
    for j in np.flatnonzero(counts):
        out[rng.choice(steps, size=counts[j], replace=False), j] = 1.0
    return out


def correlation_sums(network, presentations=50, seed=0, progress=True):
    """The four pair/triplet sums of every synapse over the frozen network's first ``presentations`` presentations,
    for the real spikes and for the time-shuffled control. Returns dict of [784, 1024] float64 arrays and info."""
    r7, tn, exp, plan = rp.setup("full", [network])
    proto = exp.nets[network].proto
    dt = proto["dt_ms"]
    steps = proto["steps"]
    path = rp.cache_root("full") / network / "frozen__0-50s.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run the frozen network's first 50 s first (run_plasticity.py, or --prepare "
                                "for COBA + inhibition)")
    with np.load(path) as d:
        seg = {k: d[k] for k in ("E_time_ms", "E_cell", "E_counts", "input_sha", "images")}
    if presentations > len(seg["E_counts"]):
        raise ValueError(f"the frozen segment holds {len(seg['E_counts'])} presentations")
    taus = dict(r1=P.TAU_PLUS_MS, r2=100.0, o1=P.TAU_MINUS_MS)  # r2: tau_x (unused by both fits: A3- = 0)
    tau_y = {k: P.triplet(network, "w_star", kind=k)["tau_y_ms"] for k in ("hip", "vis")}
    n_in, n_e = proto["n_input"], proto["n_e"]
    zero_in = np.zeros((1, n_in))
    zero_e = np.zeros((1, n_e))
    z = dict(r1=zero_in, r2=zero_in, o1=zero_e, o1s=zero_e, **{f"o2_{k}": zero_e for k in tau_y},
             **{f"o2s_{k}": zero_e for k in tau_y})
    sums = {}

    def add(key, value):
        sums[key] = sums.get(key, 0.0) + value

    rng = np.random.default_rng(seed)
    t_ms = seg["E_time_ms"].astype(np.float64)
    cells = seg["E_cell"].astype(np.int64)
    within = t_ms < presentations * steps * dt - 1e-6
    mean_rate = np.bincount(cells[within], minlength=n_e) / (presentations * steps * dt / 1000)  # Hz, each cell
    z.update(o1p=zero_e, **{f"o2p_{k}": zero_e for k in tau_y})
    tick = time.perf_counter()
    for k in range(presentations):
        drive = tn.encode(exp.pixels, int(plan[k]["image"]), proto, k)
        if hashlib.sha256(drive.numpy().tobytes()).hexdigest()[:16] != str(seg["input_sha"][k]):
            raise RuntimeError(f"presentation {k}: the regenerated input spikes are not the frozen run's")
        x = drive[:, 0].numpy().astype(np.float64)  # [steps, 784]
        keep = (t_ms >= k * steps * dt - 1e-6) & (t_ms < (k + 1) * steps * dt - 1e-6)
        st = np.rint(t_ms[keep] / dt).astype(np.int64) - k * steps
        s = np.zeros((steps, n_e))
        np.add.at(s, (st, cells[keep]), 1.0)
        ss = _shuffled(s, rng)
        sp = (rng.random((steps, n_e)) < mean_rate[None, :] * dt / 1000).astype(np.float64)
        r1, z["r1"] = _trace(x, taus["r1"], dt, z["r1"])
        r2, z["r2"] = _trace(x, taus["r2"], dt, z["r2"])
        for sfx, raster in (("", s), ("s", ss), ("p", sp)):
            o1, z[f"o1{sfx}"] = _trace(raster, taus["o1"], dt, z[f"o1{sfx}"])
            add(f"P2{sfx}", r1.T @ raster)
            add(f"D2{sfx}", x.T @ o1)
            add(f"D3{sfx}", (x * r2).T @ o1)
            for kind, ty in tau_y.items():
                o2, z[f"o2{sfx}_{kind}"] = _trace(raster, ty, dt, z[f"o2{sfx}_{kind}"])
                add(f"P3{sfx}_{kind}", r1.T @ (raster * o2))
        add("pre_count", x.sum(axis=0))
        add("post_count", s.sum(axis=0))
        if progress and ((k + 1) % 10 == 0 or k + 1 == presentations):
            spent = time.perf_counter() - tick
            print(f"  {network} open-loop sums {k + 1}/{presentations} ({spent / 60:.1f} min)", flush=True)
    seconds = presentations * steps * dt / 1000
    return sums, dict(seconds=seconds, presentations=presentations, w=exp.nets[network].w_in.astype(np.float64),
                      tau_y=tau_y)


def drift_of(kind, cfg, sums, w, sfx):
    """Total change of every synapse (uS) over the window, weights held fixed; and, for the triplet rule, its terms.
    sfx: "" real spikes, "s" shuffled, "p" independent Poisson."""
    import rules

    if kind == "pair":
        up, down = rules.stdp_amplitudes(cfg, w)
        return up * sums["P2" + sfx] - down * sums["D2" + sfx], {}
    fit = "hip" if cfg["tau_y_ms"] < 80 else "vis"
    a3 = np.asarray(cfg["a3_plus_us"], float)[None, :]
    terms = {"A2+ pairs": cfg["a2_plus_us"] * sums["P2" + sfx],
             "A3+ triplets": a3 * sums[f"P3{sfx}_{fit}"],
             "A2- pairs": -cfg["a2_minus_us"] * sums["D2" + sfx],
             "A3- triplets": -cfg["a3_minus_us"] * sums["D3" + sfx]}
    return sum(terms.values()), terms


def open_loop(network, presentations=50, seed=0):
    sums, info = correlation_sums(network, presentations, seed)
    w = info["w"]
    seconds = info["seconds"]
    present = w > 0
    w_star = P.w_star(network)
    r = P.mean_pixel_rates()
    drive0 = (w * r[:, None]).sum(axis=0)
    goals = io.load_ads_goals(network)
    active = goals > P.ACTIVE_HZ
    silent_cols = ~active
    x0 = w / w_star
    group = {g: present & (x0 >= lo) & (x0 < hi) for g, (lo, hi) in GROUPS.items()}
    arrays = dict(post_rate_hz=sums["post_count"] / seconds, pre_rate_hz=sums["pre_count"] / seconds, goals_hz=goals,
                  drive0=drive0)
    table = {}
    for name, kind, cfg in open_loop_configs(network):
        for which, sfx in (("real", ""), ("shuffled", "s"), ("poisson", "p")):
            dw, terms = drift_of(kind, cfg, sums, w, sfx)
            dw = np.where(present, dw, 0.0) / seconds  # uS per second of stream (the rules' own speed)
            tag = f"{name}__{which}"
            d_drive = (dw * r[:, None]).sum(axis=0)
            rel_drive = np.where(drive0 > 0, d_drive / np.where(drive0 > 0, drive0, 1), np.nan)  # 1/s
            corr = np.full(w.shape[1], np.nan)
            for j in np.flatnonzero(active):
                m = present[:, j]
                if m.sum() > 2 and np.std(dw[m, j]) > 0 and np.std(w[m, j]) > 0:
                    corr[j] = np.corrcoef(dw[m, j], w[m, j])[0, 1]
            arrays[f"{tag}__rel_drive_per_s"] = rel_drive
            arrays[f"{tag}__corr_with_trained"] = corr
            row = dict(
                rel_drive_per_s_median=float(np.nanmedian(rel_drive[active])),
                rel_drive_per_s_mean=float(np.nanmean(rel_drive[active])),
                rel_drive_per_s_p10=float(np.nanpercentile(rel_drive[active], 10)),
                rel_drive_per_s_p90=float(np.nanpercentile(rel_drive[active], 90)),
                corr_with_trained_median=float(np.nanmedian(corr[active])),
                mean_abs_rel_change_per_s=float(np.mean(np.abs(dw[present])) / w_star),
                mean_abs_rel_change_per_s_active=float(np.mean(np.abs(dw[present & active[None, :]])) / w_star),
                mean_abs_rel_change_per_s_silent=(float(np.mean(np.abs(dw[present & silent_cols[None, :]])) / w_star)
                                                  if (present & silent_cols[None, :]).any() else float("nan")),
                **{f"group_{g}_per_s": float(dw[m].mean() / w_star) if m.any() else np.nan for g, m in group.items()},
            )
            for term, value in terms.items():
                d = (np.where(present, value, 0.0) / seconds * r[:, None]).sum(axis=0)
                row[f"term {term} rel_drive_per_s_median"] = float(np.nanmedian(d[active] / drive0[active]))
            table[tag] = row
        real, shuf, pois = (table[f"{name}__{w_}"] for w_ in ("real", "shuffled", "poisson"))
        keys = ("rel_drive_per_s_median", "rel_drive_per_s_mean", "group_weak_per_s", "group_near_per_s",
                "group_strong_per_s")
        table[f"{name}__timing"] = {k: real[k] - shuf[k] for k in keys}  # real - shuffled
        table[f"{name}__rate_change"] = {k: shuf[k] - pois[k] for k in keys}  # shuffled - poisson
    meta = dict(network=network, presentations=presentations, seconds=seconds, w_star_us=w_star,
                groups={g: list(map(float, b)) for g, b in GROUPS.items()}, active_cells=int(active.sum()),
                rules=list(OPEN_LOOP_RULES), table=table,
                notes=["weights held at the trained values; the frozen network's own spikes (run_plasticity's frozen "
                       "0-50 s, the first presentations)",
                       "shuffled: each cell's spikes moved to random steps within each presentation (same counts)",
                       "poisson: each cell an independent Poisson process at its mean rate over the window",
                       "timing = real - shuffled: the drift that needs millisecond spike timing",
                       "rate_change = shuffled - poisson: the drift from rates that change from image to image",
                       "per second of stream at the rules' speed (x10 biology); triplet with the sliding threshold "
                       "at 1 (sensor at the goal); floors and caps ignored (open loop)",
                       "rel_drive: d/dt of sum_i w_ij r_i over its trained value, per active cell (> 1 Hz frozen)"])
    path = io.save_npz_json(OUT / f"open_loop__{network}", arrays, meta)
    print_open_loop(meta)
    print(f"saved {path}", flush=True)
    return meta


def print_open_loop(meta):
    print(f"\n{meta['network']}: open-loop drift over {meta['seconds']:g} s of the frozen network's spikes "
          f"({meta['active_cells']} active cells)", flush=True)
    head = f"  {'rule':22s} {'spikes':11s} {'drive/s med':>11s} {'p10':>8s} {'p90':>8s} {'corr(dw,w)':>10s} " \
           f"{'weak/s':>8s} {'near/s':>8s} {'strong/s':>8s}"
    print(head)
    for name in meta["rules"]:
        for which in ("real", "shuffled", "poisson", "timing", "rate_change"):
            row = meta["table"][f"{name}__{which}"]
            fmt = lambda k, f: format(row[k], f) if k in row else " " * len(format(0.0, f))  # noqa: E731
            print(f"  {name:22s} {which:11s} {row['rel_drive_per_s_median']:+11.4f} {fmt('rel_drive_per_s_p10', '+8.4f')} "
                  f"{fmt('rel_drive_per_s_p90', '+8.4f')} {fmt('corr_with_trained_median', '+10.3f')} "
                  f"{row['group_weak_per_s']:+8.4f} {row['group_near_per_s']:+8.4f} {row['group_strong_per_s']:+8.4f}")
        terms = {k: v for k, v in meta["table"][f"{name}__real"].items() if k.startswith("term ")}
        for k, v in terms.items():
            print(f"  {'':22s} {k[5:]:40s} {v:+.4f}")


# ---------------------------------------------------------------------------
# H2-H4: short closed-loop runs of the variants
# ---------------------------------------------------------------------------


def closed_loop(network, variants, smoke=False, rerun=False):
    mode = "diag_smoke" if smoke else "diag"
    r7, tn, exp, plan = rp.setup(mode, [network])
    pres_s = rp.pres_s_of(exp)
    for name in variants:
        params = diag_params(network, name)
        history = []
        tick = time.perf_counter()
        for start, stop in rp.segments(mode, pres_s):
            seg, loaded, _ = rp.run_segment(r7, tn, exp, mode, plan, network, f"diag_{name}", params, None, history,
                                            start, stop, rerun=rerun)
            history.append(seg)
            if params["rule"] is not None:
                rp.segment_accuracy(tn, exp, mode, network, f"diag_{name}", seg, start, rerun=rerun)
        print(f"  {network} {name}: done in {(time.perf_counter() - tick) / 60:.1f} min", flush=True)


def closed_loop_record(network, variants, smoke=False):
    """Every saved diagnostic run of one network: rates, accuracy, weights over time (nothing is simulated)."""
    mode = "diag_smoke" if smoke else "diag"
    r7, tn, exp, plan = rp.setup(mode, [network])
    pres_s = rp.pres_s_of(exp)
    trained = exp.nets[network].w_in.astype(np.float64)
    present = trained > 0
    w_star = P.w_star(network)
    r = P.mean_pixel_rates()
    drive0 = (trained * r[:, None]).sum(axis=0)
    x0 = trained / w_star
    groups = {g: present & (x0 >= lo) & (x0 < hi) for g, (lo, hi) in GROUPS.items()}
    active = io.load_ads_goals(network) > P.ACTIVE_HZ  # cells that fire in the frozen network (H6: the others)
    cells = {"active": present & active[None, :], "silent": present & ~active[None, :]}
    arrays, meta = dict(test_labels=exp.test_y), dict(network=network, mode=mode, variants={}, missing=[],
                                                       active_cells=int(active.sum()))
    for name in variants:
        params = diag_params(network, name)
        parts = []
        try:
            for start, stop in rp.segments(mode, pres_s):
                seg, _, _ = rp.run_segment(r7, tn, exp, mode, plan, network, f"diag_{name}", params, None, parts,
                                           start, stop, simulate=False)
                parts.append(seg)
        except FileNotFoundError:
            meta["missing"].append(name)
            continue
        key = f"{name}__"
        arrays[key + "rate_E"] = np.concatenate([p["E_counts"] for p in parts]) / exp.nets[network].proto["n_e"] / pres_s
        info = dict(label=params["label"], params=params)
        if params["rule"] is not None:
            acc_t, acc = [0.0], []
            trained_eval = rp.trained_predictions(tn, exp, network, mode, simulate=False)
            acc.append(100.0 * float(np.mean(trained_eval["pred"] == exp.test_y)))
            for part in parts:
                start = int(part["start_presentation"])
                points, res = rp.segment_accuracy(tn, exp, mode, network, f"diag_{name}", part, start, simulate=False)
                for pname, b in points.items():
                    if b == 0:
                        continue
                    acc_t.append((start + b) * pres_s)
                    acc.append(100.0 * float(np.mean(res[pname] == exp.test_y)))
            arrays[key + "acc_t_s"], arrays[key + "acc"] = np.array(acc_t), np.array(acc)
            snaps = []
            for part in parts:
                start = int(part["start_presentation"])
                for b in part["snapshot_at"]:
                    snaps.append(((start + int(b)) * pres_s, part[f"w_snapshot_{int(b):03d}"].astype(np.float64)))
            stats = []
            for t, w in snaps:
                d = (w * r[:, None]).sum(axis=0)
                floor = present & (w <= 1e-3 * w_star)
                cap = present & (w >= 0.99 * w.max())
                stats.append(dict(
                    t_s=t, corr_with_trained=float(np.corrcoef(w[present], trained[present])[0, 1]),
                    rel_drive_median=float(np.median(d[drive0 > 0] / drive0[drive0 > 0])),
                    mean_abs_change=float(np.abs(w - trained)[present].mean() / w_star),
                    at_floor=float(floor.sum() / present.sum()), at_max=float(cap.sum() / present.sum()),
                    **{f"corr_with_trained_{c}": (float(np.corrcoef(w[m], trained[m])[0, 1]) if m.sum() > 2 else np.nan)
                       for c, m in cells.items()},
                    **{f"mean_abs_change_{c}": (float(np.abs(w - trained)[m].mean() / w_star) if m.any() else np.nan)
                       for c, m in cells.items()},
                    **{f"group_{g}": float((w - trained)[m].mean() / w_star) for g, m in groups.items()}))
            for k in stats[0]:
                arrays[key + f"w_{k}"] = np.array([s[k] for s in stats])
            info.update(accuracy=acc, accuracy_t_s=acc_t, final=stats[-1])
        meta["variants"][name] = info
    path = io.save_npz_json(OUT / ("smoke" if smoke else "") / f"closed_loop__{network}", arrays, meta)
    print_closed_loop(meta, arrays)
    print(f"saved {path}", flush=True)
    return meta


def print_closed_loop(meta, arrays):
    print(f"\n{meta['network']}: closed-loop runs ({meta['mode']})", flush=True)
    for name, info in meta["variants"].items():
        rate = arrays[f"{name}__rate_E"]
        line = f"  {name:24s} E rate first/last 1 s: {rate[:5].mean():6.1f} / {rate[-5:].mean():6.1f} Hz"
        if "accuracy" in info:
            acc = " ".join(f"{t:g}s:{a:.0f}" for t, a in zip(info["accuracy_t_s"], info["accuracy"]))
            f = info["final"]
            line += (f" | acc {acc} | corr(w, trained) {f['corr_with_trained']:.3f} (active cells "
                     f"{f['corr_with_trained_active']:.3f}, silent {f['corr_with_trained_silent']:.3f}), "
                     f"|dw| active {f['mean_abs_change_active']:.2f} silent {f['mean_abs_change_silent']:.2f} w*, "
                     f"drive x{f['rel_drive_median']:.2f}, "
                     f"weak {f['group_weak']:+.2f} near {f['group_near']:+.2f} strong {f['group_strong']:+.2f} w*, "
                     f"at floor {100 * f['at_floor']:.1f} %")
        print(line, flush=True)
    if meta["missing"]:
        print(f"  not saved yet: {', '.join(meta['missing'])}", flush=True)


# ---------------------------------------------------------------------------
# H5: gain or structure?
# ---------------------------------------------------------------------------


def _weights_of(source, network, mode, exp, tn, r7, plan, times):
    """{t: X -> E} of a run: 'diag:<variant>' (the closed-loop runs' snapshots) or 'main:<variant>' (the main runs'
    kept weights, runs/weights/<network>__<variant>.npz)."""
    kind, name = source.split(":", 1)
    out = {}
    if kind == "main":
        path = rp.OUT / "weights" / f"{network}__{name}.npz"
        with np.load(path) as d:
            kept = {float(k[2:-1]): d[k].astype(np.float64) for k in d.files}
        for t in (times or sorted(kept)):
            if t in kept and t > 0:
                out[t] = kept[t]
        return out
    params = diag_params(network, name)
    pres_s = rp.pres_s_of(exp)
    parts = []
    for start, stop in rp.segments(mode, pres_s):
        seg, _, _ = rp.run_segment(r7, tn, exp, mode, plan, network, f"diag_{name}", params, None, parts, start, stop,
                                   simulate=False)
        parts.append(seg)
    for part in parts:
        start = int(part["start_presentation"])
        for b in part["snapshot_at"]:
            t = round((start + int(b)) * pres_s, 6)
            if t > 0 and (not times or any(abs(t - x) < 1e-6 for x in times)):
                out[t] = part[f"w_snapshot_{int(b):03d}"].astype(np.float64)
    return out


def renorm(network, sources, times=None, smoke=False):
    mode = "diag_smoke" if smoke else "diag"
    r7, tn, exp, plan = rp.setup(mode if any(s.startswith("diag:") for s in sources) else ("smoke" if smoke else "full"),
                                 [network])
    net = exp.nets[network]
    trained = net.w_in.astype(np.float64)
    r = P.mean_pixel_rates()
    drive0 = (trained * r[:, None]).sum(axis=0)
    scratch = io.DATA / "triplet_diagnostics" / "scratch"
    results = {}
    for source in sources:
        weights = _weights_of(source, network, mode, exp, tn, r7, plan, times)
        if not times and source.startswith("diag:"):
            weights = {t: w for t, w in weights.items() if any(abs(t - x) < 1e-6 for x in (1.0, 2.0, max(weights)))}
        for t, w in sorted(weights.items()):
            drive = (w * r[:, None]).sum(axis=0)
            ok = (drive > 0) & (drive0 > 0)
            scale = np.where(ok, drive0 / np.where(ok, drive, 1), 1.0)
            versions = {"as is": w, "drive restored (structure kept)": w * scale[None, :],
                        "gain only (trained structure)": trained / scale[None, :]}
            row = {}
            for label, wv in versions.items():
                ev = tn.evaluate(net, wv, exp.test_x, exp.test_y, scratch, tag=f"renorm_{network}")
                row[label] = 100.0 * float(np.mean(ev["pred"] == exp.test_y))
            row["drive x (median)"] = float(np.median(1 / scale[ok]))
            results[f"{source} @ {t:g} s"] = row
            print(f"  {network} {source} at {t:g} s: " + ", ".join(f"{k} {v:.1f}" for k, v in row.items()), flush=True)
    trained_acc = 100.0 * float(np.mean(tn.evaluate(net, trained, exp.test_x, exp.test_y, scratch,
                                                    tag=f"renorm_{network}")["pred"] == exp.test_y))
    meta = dict(network=network, trained_accuracy=trained_acc, test_images=int(len(exp.test_y)), results=results,
                notes=["drive = sum_i w_ij r_i (r_i: each input's mean rate over the test set)",
                       "drive restored: each cell's weights scaled so that its drive is the trained one",
                       "gain only: the trained weights scaled to each cell's new drive"])
    tag = "smoke_" if smoke else ""
    io.save_json(OUT / f"{tag}renorm__{network}.json", meta)
    print(f"  {network}: trained accuracy {trained_acc:.1f} % ({len(exp.test_y)} test images)", flush=True)
    return meta


# ---------------------------------------------------------------------------
# Summary of everything saved
# ---------------------------------------------------------------------------


def summary():
    for path in sorted(OUT.glob("open_loop__*.json")):
        print_open_loop(json.loads(path.read_text()))
    for sub in ("", "smoke"):
        for path in sorted((OUT / sub).glob("closed_loop__*.json")):
            arrays, meta = io.load_npz_json(path)
            print_closed_loop(meta, arrays)
    for path in sorted(OUT.glob("*renorm__*.json")):
        meta = json.loads(path.read_text())
        print(f"\n{meta['network']}: gain or structure? (trained {meta['trained_accuracy']:.1f} %)")
        for k, row in meta["results"].items():
            print(f"  {k:40s} " + ", ".join(f"{a} {b:.1f}" for a, b in row.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("open-loop", help="H1, H2: the drift of every rule from the frozen network's own spikes")
    a.add_argument("--networks", nargs="+", choices=io.NETWORKS, default=list(io.NETWORKS))
    a.add_argument("--presentations", type=int, default=50, help="first presentations of the frozen run (50 = 10 s)")
    a.add_argument("--threads", type=int, default=0)
    a.add_argument("--smoke", action="store_true", help="5 presentations (1 s): checks the code")
    b = sub.add_parser("closed-loop", help="H2-H4: 10-s runs of the diagnostic variants (and their record)")
    b.add_argument("--networks", nargs="+", choices=io.NETWORKS, default=list(io.NETWORKS))
    b.add_argument("--variants", nargs="+", choices=list(DIAG_VARIANTS), default=list(DEFAULT_DIAG))
    b.add_argument("--smoke", action="store_true", help="2 s, 64 test images")
    b.add_argument("--rerun", action="store_true")
    b.add_argument("--record-only", action="store_true", help="only the record of what is saved")
    b.add_argument("--no-record", action="store_true", help="run only (cluster jobs; a last --record-only job records)")
    b.add_argument("--threads", type=int, default=0)
    c = sub.add_parser("renorm", help="H5: accuracy of a run's weights with the gain undone, and with only the gain")
    c.add_argument("--networks", nargs="+", choices=io.NETWORKS, default=list(io.NETWORKS))
    c.add_argument("--sources", nargs="+", default=["diag:triplet_hip", "diag:additive_pair", "diag:vr"],
                   help="diag:<variant> (closed-loop runs) or main:<variant> (the main runs' kept weights)")
    c.add_argument("--times", nargs="+", type=float, default=None, help="seconds (default: 1, 2 and the last)")
    c.add_argument("--smoke", action="store_true")
    c.add_argument("--threads", type=int, default=0)
    d = sub.add_parser("summary", help="print everything saved")
    d.add_argument("--smoke", action="store_true", help="(ignored; for the cluster scripts' smoke option)")
    args = parser.parse_args()
    if getattr(args, "threads", 0):
        import torch

        torch.set_num_threads(args.threads)
    if args.cmd == "summary":
        return summary()
    P.assert_targets(networks=args.networks)
    for network in args.networks:
        if args.cmd == "open-loop":
            open_loop(network, 5 if args.smoke else args.presentations)
        elif args.cmd == "closed-loop":
            if not args.record_only:
                closed_loop(network, args.variants, smoke=args.smoke, rerun=args.rerun)
            if not args.no_record:
                closed_loop_record(network, args.variants, smoke=args.smoke)
        else:
            renorm(network, args.sources, args.times, smoke=args.smoke)


if __name__ == "__main__":
    main()
