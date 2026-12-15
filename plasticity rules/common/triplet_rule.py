"""Triplet STDP of Pfister & Gerstner (2006), the full model, for large projections.

Part 5 runs it on the 784 x 1024 X -> E projection of the trained exp022 networks, next to van Rossum and
Gütig (common/network_rules.py). Like network_rules it computes the updates only where spikes occurred:
potentiation in the columns of the cells that fired, depression in the rows of the inputs that arrived.
5_rule_comparison/rules.run_triplet is the same rule for independent synapses (the two-cell bench); the
calibration notebook and test_triplet_rule (below) check that the two agree, and the notebook checks the bench
against Pfister & Gerstner's own fits (their Tables 3 and 4: the fitting errors E are reproduced).

Per synapse i -> j (pre i, post j), Pfister & Gerstner's Eqs. 1-4:
    traces of input i:  r1 (tau_plus), r2 (tau_x);   traces of cell j:  o1 (tau_minus), o2 (tau_y)
    pre spike of i at t:    w_ij -= o1_j(t) [A2- s_j + A3- r2_i(t - eps)]
    post spike of j at t:   w_ij += r1_i(t) [A2+ s_j + A3+_j o2_j(t - eps)]
    all_to_all: each spike adds 1 to its traces; nearest (Nearest-Spike): each spike sets its traces to 1, so only
    the latest spike is remembered. Every step reads the traces before its own spikes change them (eps; same-step
    pre and post do not pair). The minimal models have A2+ = 0 (visual cortex) and/or A3- = 0.
    sliding threshold (the paper's BCM section: A2+- -> A2+- <nu^p> / rho0^p), per cell with rho0 = the cell's goal:
        s_j = (nu_bar_j / goal_j)^p, nu_bar_j <- nu_bar_j exp(-dt / tau_r_j) + post_j (1000 / tau_r_j)  [Hz]
        nu_bar starts at the goal. Step t uses nu_bar decayed to t, before its own post spikes; p = 0: s = 1.
        tau_r_ms: one value, or one per cell (v3, the matching, 11 Dec 2026; part 5 sets it per cell, parameters.triplet_tau_r).
    A3+_j may differ per cell (parameters.triplet sets it so that each cell's input drive does not drift at its goal
    rate under uncorrelated firing).

Same conventions as network_rules: presynaptic arrivals and emitted postsynaptic spikes; every term of a step uses
the start-of-step weight (the rule is additive, so only the floor uses it); existing_only keeps zero weights at zero
and existing ones at or above floor_fraction w_max; snnlab then clips to [w_min, w_max].
"""

from __future__ import annotations

import math

import torch

NAME = "daria.triplet_pfister_gerstner/v3"  # v3: tau_r per cell
STATE_UNITS = {"r1": "1", "r2": "1", "o1": "1", "o2": "1", "rate": "Hz", "goal": "Hz", "a3_plus": "uS", "tau_r": "ms"}
PAIRINGS = ("all_to_all", "nearest")
REQUIRED = {
    "a2_plus_us",
    "a3_plus_us",
    "a2_minus_us",
    "a3_minus_us",
    "tau_plus_ms",
    "tau_minus_ms",
    "tau_x_ms",
    "tau_y_ms",
    "w_max_us",
    "pairing",
    "slide_p",
    "tau_r_ms",
    "goals_hz",
    "existing_only",
    "floor_fraction",
}


def validate(config):
    missing = REQUIRED - set(config)
    if missing:
        raise ValueError(f"{NAME}: missing config {sorted(missing)}")
    if config["pairing"] not in PAIRINGS:
        raise ValueError(f"{NAME}: pairing must be one of {PAIRINGS}")
    for key in ("tau_plus_ms", "tau_minus_ms", "tau_x_ms", "tau_y_ms", "w_max_us"):
        if not config[key] > 0:
            raise ValueError(f"{NAME}: {key} must be positive")
    tau_r = config["tau_r_ms"]
    tau_r = tau_r if isinstance(tau_r, (list, tuple)) else [tau_r]
    if not tau_r or any(not math.isfinite(x) or x <= 0 for x in tau_r):
        raise ValueError(f"{NAME}: tau_r_ms must be finite and positive")
    for key in ("a2_plus_us", "a2_minus_us", "a3_minus_us", "slide_p", "floor_fraction"):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"{NAME}: {key} must be finite and nonnegative")
    a3 = config["a3_plus_us"]
    a3 = a3 if isinstance(a3, (list, tuple)) else [a3]
    if not a3 or any(not math.isfinite(x) or x < 0 for x in a3):
        raise ValueError(f"{NAME}: a3_plus_us must be finite and nonnegative")
    goals = config["goals_hz"]
    goals = goals if isinstance(goals, (list, tuple)) else [goals]
    if not goals or any(not math.isfinite(g) or g <= 0 for g in goals):
        raise ValueError(f"{NAME}: goals_hz must be positive")


def _per_cell(value, n_post, dtype, name):
    x = torch.as_tensor(value if isinstance(value, (list, tuple)) else [value], dtype=dtype)
    if x.numel() == 1:
        x = x.expand(n_post).clone()
    if x.numel() != n_post:
        raise ValueError(f"{NAME}: {name} needs one value or one per target cell ({n_post})")
    return x.reshape(1, n_post)


# Continuing a run from saved weights (part 5's 50-s segments): the sliding threshold's sensor is not in snnlab's
# checkpoint, but it follows from the E spikes so far (run_plasticity rebuilds it as part 7 rebuilds ADS's). A caller
# sets INITIAL_RATE (one value per target cell, Hz) before the run and back to None after; initialize starts the
# sensor there and counts the restore in RESTORED. None (the default): the sensor starts at the goals.
INITIAL_RATE = None
RESTORED = 0


def initialize(ctx):
    global RESTORED
    w = ctx.weights
    cfg = ctx.config
    n_pre, n_post = w.shape
    goal = _per_cell(cfg["goals_hz"], n_post, w.dtype, "goals_hz")
    rate = goal.clone()  # the sliding threshold's sensor starts at the goal
    if INITIAL_RATE is not None:
        given = torch.as_tensor(INITIAL_RATE, dtype=w.dtype).reshape(-1)
        if given.numel() != n_post:
            raise RuntimeError(f"{NAME}: INITIAL_RATE has {given.numel()} values for {n_post} target cells")
        rate = given.reshape(1, n_post).clone()
        RESTORED += 1
    return {
        "r1": w.new_zeros((1, n_pre)),
        "r2": w.new_zeros((1, n_pre)),
        "o1": w.new_zeros((1, n_post)),
        "o2": w.new_zeros((1, n_post)),
        "rate": rate,
        "goal": goal,
        "a3_plus": _per_cell(cfg["a3_plus_us"], n_post, w.dtype, "a3_plus_us"),
        "tau_r": _per_cell(cfg["tau_r_ms"], n_post, w.dtype, "tau_r_ms"),
    }


def _keep_existing(cfg, change, sub):
    """Zero weights stay zero; existing ones stay at or above the floor."""
    if not cfg["existing_only"]:
        return change
    present = sub > 0
    floor = float(cfg["floor_fraction"]) * float(cfg["w_max_us"])
    change = torch.where(present, torch.maximum(change, floor - sub), change)
    return change * present.to(change.dtype)


def step(ctx):
    """One time step. Returns (weight_delta, new_state)."""
    cfg = ctx.config
    w = ctx.weights  # [n_pre, n_post], start of step
    pre = ctx.pre_spikes  # [1, n_pre] arrivals in this step
    post = ctx.post_spikes  # [1, n_post] emitted in this step
    state = ctx.state
    dt_ms = ctx.dt_ms
    r1 = state["r1"] * math.exp(-dt_ms / float(cfg["tau_plus_ms"]))  # read before this step's spikes (eps)
    r2 = state["r2"] * math.exp(-dt_ms / float(cfg["tau_x_ms"]))
    o1 = state["o1"] * math.exp(-dt_ms / float(cfg["tau_minus_ms"]))
    o2 = state["o2"] * math.exp(-dt_ms / float(cfg["tau_y_ms"]))
    tau_r = state["tau_r"]
    rate = state["rate"] * torch.exp(-dt_ms / tau_r)  # decayed to now, before this step's spikes
    p_slide = float(cfg["slide_p"])
    s = (rate / state["goal"]).pow(p_slide) if p_slide else torch.ones_like(rate)

    delta = torch.zeros_like(w)
    rows = pre[0].nonzero(as_tuple=True)[0]
    cols = post[0].nonzero(as_tuple=True)[0]
    if cols.numel():  # potentiation of the columns of the cells that fired now
        gain = float(cfg["a2_plus_us"]) * s[0, cols] + state["a3_plus"][0, cols] * o2[0, cols]
        delta[:, cols] += r1[0][:, None] * gain[None, :]
    if rows.numel():  # depression of the rows of the inputs that arrived now
        loss = float(cfg["a2_minus_us"]) * s[0][None, :] + float(cfg["a3_minus_us"]) * r2[0, rows][:, None]
        delta[rows, :] -= o1[0][None, :] * loss
    if cfg["existing_only"]:
        if cols.numel():
            delta[:, cols] = _keep_existing(cfg, delta[:, cols], w[:, cols])
        if rows.numel():
            delta[rows, :] = _keep_existing(cfg, delta[rows, :], w[rows, :])
    if cfg["pairing"] == "nearest":
        spiked_pre, spiked_post = pre.bool(), post.bool()
        one_pre, one_post = torch.ones_like(r1), torch.ones_like(o1)
        traces = dict(r1=torch.where(spiked_pre, one_pre, r1), r2=torch.where(spiked_pre, one_pre, r2),
                      o1=torch.where(spiked_post, one_post, o1), o2=torch.where(spiked_post, one_post, o2))
    else:
        traces = dict(r1=r1 + pre, r2=r2 + pre, o1=o1 + post, o2=o2 + post)
    new_state = dict(traces, rate=rate + post * (1000.0 / tau_r), goal=state["goal"],
                     a3_plus=state["a3_plus"], tau_r=tau_r)
    return delta, new_state


def register():
    """Register the rule once per Python process; safe to call again."""
    from snnlab import extensions as E

    try:
        return E.get("plasticity", NAME)
    except ValueError:
        return E.register_plasticity(NAME, step, initialize=initialize, state_units=STATE_UNITS, validate=validate)


def _config(*, a2_plus_us, a3_plus_us, a2_minus_us, a3_minus_us, tau_plus_ms, tau_minus_ms, tau_x_ms, tau_y_ms,
            w_max_us, pairing, slide_p, tau_r_ms, goals_hz, existing_only, floor_fraction):
    as_list = lambda x: [float(v) for v in x] if hasattr(x, "__len__") else float(x)  # noqa: E731
    config = dict(a2_plus_us=float(a2_plus_us), a3_plus_us=as_list(a3_plus_us), a2_minus_us=float(a2_minus_us),
                  a3_minus_us=float(a3_minus_us), tau_plus_ms=float(tau_plus_ms), tau_minus_ms=float(tau_minus_ms),
                  tau_x_ms=float(tau_x_ms or 100.0), tau_y_ms=float(tau_y_ms), w_max_us=float(w_max_us),
                  pairing=str(pairing), slide_p=float(slide_p), tau_r_ms=as_list(tau_r_ms), goals_hz=as_list(goals_hz),
                  existing_only=bool(existing_only), floor_fraction=float(floor_fraction))
    validate(config)
    return config


def rule(*, a2_plus_us=0.0, a3_plus_us, a2_minus_us, a3_minus_us=0.0, tau_plus_ms=16.8, tau_minus_ms=33.7,
         tau_x_ms=100.0, tau_y_ms, w_max_us, pairing="all_to_all", slide_p=2.0, tau_r_ms=5000.0, goals_hz=1.0,
         existing_only=True, floor_fraction=1e-6):
    """A CustomPlasticity for one projection (registers the rule if needed).

    a3_plus_us, goals_hz and tau_r_ms: one value, or one per target cell (lists)."""
    from snnlab import lang
    from snnlab.plasticity import CustomPlasticity

    register()
    config = _config(a2_plus_us=a2_plus_us, a3_plus_us=a3_plus_us, a2_minus_us=a2_minus_us, a3_minus_us=a3_minus_us,
                     tau_plus_ms=tau_plus_ms, tau_minus_ms=tau_minus_ms, tau_x_ms=tau_x_ms, tau_y_ms=tau_y_ms,
                     w_max_us=w_max_us, pairing=pairing, slide_p=slide_p, tau_r_ms=tau_r_ms, goals_hz=goals_hz,
                     existing_only=existing_only, floor_fraction=floor_fraction)
    return CustomPlasticity(definition=NAME, w_min=0.0 * lang.uS, w_max=w_max_us * lang.uS, config=config)


def test_triplet_rule(pairing="all_to_all", n=24, seconds=3.0, seed=0, dt_ms=0.1):
    """step() against 5_rule_comparison/rules.run_triplet: n inputs x n cells, input i -> cell i compared with the
    bench's column i (pre train i, post train i), with every term of the full model switched on (A2+, A3+, A2-, A3-,
    the sliding threshold). Needs torch, not snnlab. Returns the largest difference (float64; expect ~1e-15) and the
    largest change, so a pass is not trivially zero."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "5_rule_comparison"))
    import rules

    rng = np.random.default_rng(seed)
    steps = int(round(seconds * 1000 / dt_ms))
    pre = rng.random((steps, n)) < rng.uniform(5, 40, n) * dt_ms / 1000
    post = rng.random((steps, n)) < rng.uniform(5, 60, n) * dt_ms / 1000
    pre[100, :], post[100, :] = True, True  # same-step spikes must not pair
    goals = rng.uniform(5, 30, n)
    tau_r = rng.uniform(200.0, 2000.0, n)  # one per cell
    a3 = rng.uniform(0.5, 3.0, n) * 1e-3
    w0 = rng.uniform(0.02, 0.2, n)
    w0[:2] = 1e-6  # near the floor
    cfg = _config(a2_plus_us=4e-4, a3_plus_us=a3.tolist(), a2_minus_us=1e-3, a3_minus_us=3e-4, tau_plus_ms=16.8,
                  tau_minus_ms=33.7, tau_x_ms=101.0, tau_y_ms=114.0, w_max_us=0.25, pairing=pairing, slide_p=2.0,
                  tau_r_ms=tau_r.tolist(), goals_hz=goals.tolist(), existing_only=True, floor_fraction=1e-6)
    w = torch.tensor(np.diag(w0), dtype=torch.float64)
    ctx = SimpleNamespace(weights=w, config=cfg, dt_ms=dt_ms, state=None, pre_spikes=None, post_spikes=None)
    state = initialize(ctx)
    for t in range(steps):
        ctx.weights, ctx.state = w, state
        ctx.pre_spikes = torch.tensor(pre[t][None, :], dtype=torch.float64)
        ctx.post_spikes = torch.tensor(post[t][None, :], dtype=torch.float64)
        delta, state = step(ctx)
        w = (w + delta).clamp(0.0, cfg["w_max_us"])
    bench = rules.run_triplet(rules.triplet_stdp(dict(cfg, a3_plus_us=a3, goals_hz=goals, tau_r_ms=tau_r)), pre, post, w0)
    got = torch.diagonal(w).numpy()
    return float(np.abs(got - bench["w"]).max()), float(np.abs(bench["w"] - w0).max())
