"""Van Rossum and Gütig STDP, with optional homeostasis, for large projections.

Section 3 runs the rules on the 784 x 1024 sensory projection of the trained exp022
networks. ``vanrossum_rule`` (v2) is the validated reference implementation, but it
builds several dense 784 x 1024 tensors in every step. This rule computes the same
updates only where spikes occurred: potentiation in the columns of the cells that
fired, depression in the rows of the inputs that arrived. Notebook 1.9 checks that
it equals ``vanrossum_rule`` and snnlab's built-in ``NonlinearSTDP``.

STDP, per synapse, Delta t = t_post - t_pre, w_hat = w / w_max (w_min = 0):
    pre before post: w += K(Delta t) [a_plus (1 - w_hat)^mu_plus + nu w]
    post before pre: w += K(Delta t) [-a_minus w_hat^mu_minus + nu w]
    K = exp(-Delta t / tau_plus) for Delta t > 0, exp(Delta t / tau_minus) for Delta t < 0,
    nu ~ N(0, sigma^2), a fresh draw per update
This is snnlab's NonlinearSTDP plus van Rossum's noise term.
    van Rossum (2000): a_plus = c_p, mu_plus = 0, a_minus = c_d w_max, mu_minus = 1
    Gütig (2003):      a_plus = lambda w_max, a_minus = alpha lambda w_max,
                       mu_plus = mu_minus = mu, sigma = 0
Time constants: rule(tau_ms=...) gives one window time constant for both sides (the
config then holds "tau_ms" only, as before the matching of 11 Dec 2026, so older runs keep their
cache keys); rule(tau_plus_ms=..., tau_minus_ms=...) gives the two sides their own
(part 5 since the matching (11 Dec 2026): Bi & Poo's 16.8 ms and 33.7 ms). The presynaptic trace
decays with tau_plus, the postsynaptic trace with tau_minus.

Pairing: "restricted" (van Rossum's nearest-spike rule, NEST stdp_nn_restr_synapse)
or "all_to_all" (snnlab's traces; Gütig's paper; part 5 since the matching (11 Dec 2026)). Same conventions as snnlab:
presynaptic arrivals and emitted postsynaptic spikes; same-step pairs do not pair;
every term of a step uses the start-of-step weight; snnlab then clips to
[w_min, w_max].

existing_only: synapses with w = 0 stay at 0 (no synapse is created), and an
existing synapse cannot fall below floor_fraction * w_max (so it is never lost).
The trained exp022 matrices are sparse (PING 32 %, COBA 82 % zeros); notebook 3.1
explains why only existing synapses should learn.

Homeostasis (van Rossum's synaptic scaling with integral control, Eq. 3):
    "none"
    "cell"     one rate sensor per postsynaptic cell, with its own goal (goals_hz);
               every input of a cell is multiplied by the same factor
    "network"  one sensor of the population mean rate, with one goal (goal_hz);
               every synapse of the projection is multiplied by the same factor
The sensor, the integral and the float32-safe deferred application are exactly
those of ``vanrossum_rule`` (Kahan-summed log-growth, applied once it reaches
``apply_at``).
"""

from __future__ import annotations

import math

import torch

NAME = "daria.network_stdp/v1"
NO_SPIKE = 1.0e9  # age before a cell's first spike; finite, as snnlab requires
STATE_UNITS = {
    "pre_age": "1",
    "post_age": "1",
    "pre_trace": "1",
    "post_trace": "1",
    "goal": "Hz",
    "rate": "Hz",
    "integral": "1",
    "pending": "1",
    "pending_comp": "1",
}
HOMEOSTASIS = ("none", "cell", "network")
PAIRINGS = ("restricted", "all_to_all")
_GENERATORS: dict[int, torch.Generator] = {}


def _taus(cfg):
    """(tau_plus, tau_minus) in ms: the two given, or tau_ms for both (configs before the matching of 11 Dec 2026)."""
    if "tau_plus_ms" in cfg:
        return float(cfg["tau_plus_ms"]), float(cfg["tau_minus_ms"])
    return float(cfg["tau_ms"]), float(cfg["tau_ms"])


def reset_noise(seed):
    """Start the noise stream of ``seed`` again from its beginning."""
    _GENERATORS[int(seed)] = torch.Generator().manual_seed(int(seed))


def _generator(seed):
    if int(seed) not in _GENERATORS:
        reset_noise(seed)
    return _GENERATORS[int(seed)]


def validate(config):
    required = {
        "a_plus_us",
        "a_minus_us",
        "mu_plus",
        "mu_minus",
        "sigma",
        "pairing",
        "seed",
        "w_max_us",
        "existing_only",
        "floor_fraction",
        "homeostasis",
        "goals_hz",
        "goal_hz",
        "tau_rate_ms",
        "beta",
        "gamma",
        "apply_at",
    }
    missing = required - set(config)
    if "tau_ms" not in config and not {"tau_plus_ms", "tau_minus_ms"} <= set(config):
        missing.add("tau_ms (or tau_plus_ms and tau_minus_ms)")
    if missing:
        raise ValueError(f"{NAME}: missing config {sorted(missing)}")
    for tau in _taus(config):
        if not tau > 0:
            raise ValueError(f"{NAME}: the window time constants must be positive")
    if config["pairing"] not in PAIRINGS:
        raise ValueError(f"{NAME}: pairing must be one of {PAIRINGS}")
    if config["homeostasis"] not in HOMEOSTASIS:
        raise ValueError(f"{NAME}: homeostasis must be one of {HOMEOSTASIS}")
    for key in ("a_plus_us", "a_minus_us", "mu_plus", "mu_minus", "sigma"):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"{NAME}: {key} must be finite and nonnegative")
    for key in ("beta", "gamma", "goal_hz", "floor_fraction"):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"{NAME}: {key} must be finite and nonnegative")
    for key in ("w_max_us", "tau_rate_ms", "apply_at"):
        if not config[key] > 0:
            raise ValueError(f"{NAME}: {key} must be positive")
    if config["homeostasis"] == "cell":
        goals = config["goals_hz"]
        if not goals or any(not math.isfinite(g) or g < 0 for g in goals):
            raise ValueError(f"{NAME}: cell homeostasis needs nonnegative goals_hz")


def initialize(ctx):
    """Ages and traces per cell; the homeostasis sensor per cell or per network."""
    w = ctx.weights
    cfg = ctx.config
    n_pre, n_post = w.shape
    if cfg["homeostasis"] == "cell":
        if len(cfg["goals_hz"]) != n_post:
            raise ValueError(f"{NAME}: goals_hz needs one goal per target cell")
        goal = torch.tensor(cfg["goals_hz"], dtype=w.dtype).reshape(1, n_post)
    else:
        goal = w.new_full((1, 1), float(cfg["goal_hz"]))
    return {
        "pre_age": w.new_full((1, n_pre), NO_SPIKE),
        "post_age": w.new_full((1, n_post), NO_SPIKE),
        "pre_trace": w.new_zeros((1, n_pre)),
        "post_trace": w.new_zeros((1, n_post)),
        "goal": goal,
        "rate": goal.clone(),  # the sensor starts at the goal (snnlab's convention)
        "integral": torch.zeros_like(goal),
        "pending": torch.zeros_like(goal),
        "pending_comp": torch.zeros_like(goal),
    }


def _noise(cfg, shape, dtype):
    return float(cfg["sigma"]) * torch.randn(
        shape, generator=_generator(cfg["seed"]), dtype=dtype
    )


def _potentiation(cfg, sub, age_pre, age_post_cols, pre_trace, dt_ms):
    """Change of the columns of the cells that fired now; sub = w[:, cols]."""
    tau = _taus(cfg)[0]
    if cfg["pairing"] == "restricted":
        lag = age_pre[0]  # steps since each input's latest arrival before now
        ok = (lag < 0.5 * NO_SPIKE)[:, None] & (lag[:, None] <= age_post_cols[None, :])
        amp = torch.exp(-lag * dt_ms / tau)[:, None] * ok.to(sub.dtype)
    else:
        amp = pre_trace[0][:, None].expand_as(sub)
    mu = float(cfg["mu_plus"])
    a_plus = float(cfg["a_plus_us"])
    if mu == 0.0:
        change = amp * a_plus
    else:
        w_max = float(cfg["w_max_us"])
        change = amp * (a_plus * ((w_max - sub) / w_max).clamp(0, 1).pow(mu))
    if float(cfg["sigma"]) > 0:
        change = change + amp * _noise(cfg, sub.shape, sub.dtype) * sub
    return change


def _depression(cfg, sub, age_post, age_pre_rows, post_trace, dt_ms):
    """Change of the rows of the inputs that arrived now; sub = w[rows, :]."""
    tau = _taus(cfg)[1]
    if cfg["pairing"] == "restricted":
        age = age_post[0]  # steps since each cell's latest spike before now
        ok = (age < 0.5 * NO_SPIKE)[None, :] & (age[None, :] <= age_pre_rows[:, None])
        amp = torch.exp(-age * dt_ms / tau)[None, :] * ok.to(sub.dtype)
    else:
        amp = post_trace[0][None, :].expand_as(sub)
    mu = float(cfg["mu_minus"])
    a_minus = float(cfg["a_minus_us"])
    w_max = float(cfg["w_max_us"])
    factor = (sub / w_max).clamp(0, 1)
    if mu != 1.0:
        factor = factor.pow(mu)
    change = -amp * (a_minus * factor)
    if float(cfg["sigma"]) > 0:
        change = change + amp * _noise(cfg, sub.shape, sub.dtype) * sub
    return change


def _keep_existing(cfg, change, sub):
    """Zero weights stay zero; existing ones stay at or above the floor."""
    present = sub > 0
    floor = float(cfg["floor_fraction"]) * float(cfg["w_max_us"])
    change = torch.where(present, torch.maximum(change, floor - sub), change)
    return change * present.to(change.dtype)


def _homeostasis(cfg, w, post, state, dt_ms, delta):
    """Van Rossum's PI scaling, per cell or per network; adds to delta in place.

    Returns the new sensor state and where a factor was applied: None, the
    columns (cell), or "all" (network).
    """
    tau_rate = float(cfg["tau_rate_ms"])
    dt_s = dt_ms / 1000.0
    spikes = post if cfg["homeostasis"] == "cell" else post.mean(dim=1, keepdim=True)
    rate = state["rate"] * math.exp(-dt_ms / tau_rate) + spikes * (1000.0 / tau_rate)
    error = state["goal"] - rate
    integral = state["integral"] + dt_s * error
    growth = torch.log1p(
        dt_s * (float(cfg["beta"]) * error + float(cfg["gamma"]) * integral)
    )
    # Kahan summation of the log-growth (float32 safe).
    y = growth - state["pending_comp"]
    total = state["pending"] + y
    comp = (total - state["pending"]) - y
    apply = total.abs() >= float(cfg["apply_at"])
    applied = None
    if bool(apply.any()):
        if cfg["homeostasis"] == "cell":
            applied = apply[0].nonzero(as_tuple=True)[0]
            delta[:, applied] += w[:, applied] * torch.expm1(total[0, applied])[None, :]
        else:
            applied = "all"
            delta += w * torch.expm1(total)
    zero = torch.zeros_like(total)
    new_state = dict(
        goal=state["goal"],
        rate=rate,
        integral=integral,
        pending=torch.where(apply, zero, total),
        pending_comp=torch.where(apply, zero, comp),
    )
    return new_state, applied


def step(ctx):
    """One time step. Returns (weight_delta, new_state)."""
    cfg = ctx.config
    w = ctx.weights  # [n_pre, n_post], start of step
    pre = ctx.pre_spikes  # [1, n_pre] arrivals in this step
    post = ctx.post_spikes  # [1, n_post] emitted in this step
    state = ctx.state
    dt_ms = ctx.dt_ms

    age_pre = (state["pre_age"] + 1.0).clamp(max=NO_SPIKE)
    age_post = (state["post_age"] + 1.0).clamp(max=NO_SPIKE)
    tau_plus, tau_minus = _taus(cfg)
    pre_trace = state["pre_trace"] * math.exp(-dt_ms / tau_plus)  # read before this step's jumps
    post_trace = state["post_trace"] * math.exp(-dt_ms / tau_minus)

    delta = torch.zeros_like(w)
    rows = pre[0].nonzero(as_tuple=True)[0]
    cols = post[0].nonzero(as_tuple=True)[0]
    if cols.numel():
        sub = w[:, cols]
        delta[:, cols] += _potentiation(
            cfg, sub, age_pre, age_post[0, cols], pre_trace, dt_ms
        )
    if rows.numel():
        sub = w[rows, :]
        delta[rows, :] += _depression(
            cfg, sub, age_post, age_pre[0, rows], post_trace, dt_ms
        )
    new_state = {
        "pre_age": torch.where(pre.bool(), torch.zeros_like(age_pre), age_pre),
        "post_age": torch.where(post.bool(), torch.zeros_like(age_post), age_post),
        "pre_trace": pre_trace + pre,
        "post_trace": post_trace + post,
    }
    applied = None
    if cfg["homeostasis"] == "none":
        new_state.update(
            {
                k: state[k]
                for k in ("goal", "rate", "integral", "pending", "pending_comp")
            }
        )
    else:
        sensor, applied = _homeostasis(cfg, w, post, state, dt_ms, delta)
        new_state.update(sensor)
    if cfg["existing_only"]:
        # Applied to the summed change (STDP and scaling), so a synapse whose
        # input and cell both fired obeys the floor too. Idempotent.
        if applied == "all":
            delta = _keep_existing(cfg, delta, w)
        else:
            if applied is not None:
                cols = torch.unique(torch.cat([cols, applied]))
            if cols.numel():
                delta[:, cols] = _keep_existing(cfg, delta[:, cols], w[:, cols])
            if rows.numel():
                delta[rows, :] = _keep_existing(cfg, delta[rows, :], w[rows, :])
    return delta, new_state


def register():
    """Register the rule once per Python process; safe to call again."""
    from snnlab import extensions as E

    try:
        return E.get("plasticity", NAME)
    except ValueError:
        return E.register_plasticity(
            NAME,
            step,
            initialize=initialize,
            state_units=STATE_UNITS,
            validate=validate,
        )


def rule(
    *,
    a_plus_us,
    a_minus_us,
    mu_plus,
    mu_minus,
    w_max_us,
    tau_ms=None,
    tau_plus_ms=None,
    tau_minus_ms=None,
    sigma=0.0,
    pairing="restricted",
    seed=0,
    existing_only=True,
    floor_fraction=1e-6,
    homeostasis="none",
    goals_hz=None,
    goal_hz=0.0,
    tau_rate_ms=1e5,
    beta=4e-5,
    gamma=1e-7,
    apply_at=1e-4,
):
    """A CustomPlasticity for one projection (registers the rule if needed)."""
    from snnlab import lang
    from snnlab.plasticity import CustomPlasticity

    register()
    if (tau_plus_ms is None) != (tau_minus_ms is None):
        raise ValueError(f"{NAME}: give both tau_plus_ms and tau_minus_ms, or tau_ms")
    if tau_plus_ms is None:
        if tau_ms is None:
            raise ValueError(f"{NAME}: give tau_ms, or tau_plus_ms and tau_minus_ms")
        taus = dict(tau_ms=float(tau_ms))  # one time constant: the config as before the matching of 11 Dec 2026
    else:
        taus = dict(tau_plus_ms=float(tau_plus_ms), tau_minus_ms=float(tau_minus_ms))
    config = dict(
        a_plus_us=float(a_plus_us),
        a_minus_us=float(a_minus_us),
        mu_plus=float(mu_plus),
        mu_minus=float(mu_minus),
        **taus,
        sigma=float(sigma),
        pairing=str(pairing),
        seed=int(seed),
        w_max_us=float(w_max_us),
        existing_only=bool(existing_only),
        floor_fraction=float(floor_fraction),
        homeostasis=str(homeostasis),
        goals_hz=[float(g) for g in goals_hz] if goals_hz is not None else [],
        goal_hz=float(goal_hz),
        tau_rate_ms=float(tau_rate_ms),
        beta=float(beta),
        gamma=float(gamma),
        apply_at=float(apply_at),
    )
    return CustomPlasticity(
        definition=NAME, w_min=0.0 * lang.uS, w_max=w_max_us * lang.uS, config=config
    )


def vanrossum(*, c_p_us, c_d, w_max_us, **kwargs):
    """Van Rossum's rule: constant potentiation c_p, depression c_d * w (tau_ms, or tau_plus_ms and tau_minus_ms)."""
    return rule(
        a_plus_us=c_p_us,
        a_minus_us=c_d * w_max_us,
        mu_plus=0.0,
        mu_minus=1.0,
        w_max_us=w_max_us,
        **kwargs,
    )


def gutig(*, lam, alpha, mu, w_max_us, **kwargs):
    """Gütig's rule: lambda w_max (1 - w_hat)^mu up, alpha lambda w_max w_hat^mu down (tau_ms, or tau_plus_ms and
    tau_minus_ms)."""
    return rule(
        a_plus_us=lam * w_max_us,
        a_minus_us=alpha * lam * w_max_us,
        mu_plus=mu,
        mu_minus=mu,
        w_max_us=w_max_us,
        **kwargs,
    )


def test_network_rule(pairing="all_to_all", n=24, seconds=3.0, seed=0, dt_ms=0.1, mu=(0.0, 1.0)):
    """step() against 5_rule_comparison/rules.run_stdp: n inputs x n cells, input i -> cell i compared with the
    bench's column i, with Bi & Poo's two time constants (16.8, 33.7 ms), no noise, no homeostasis. mu = (mu_plus,
    mu_minus): (0, 1) is van Rossum, (mu, mu) Gütig. Needs torch, not snnlab. Returns the largest difference (float64;
    expect ~1e-15) and the largest change, so a pass is not trivially zero."""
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
    w_max = 0.25
    w0 = rng.uniform(0.02, 0.2, n)
    w0[:2] = 1e-6  # near the floor
    cfg = dict(a_plus_us=3e-3, a_minus_us=0.05 * w_max, mu_plus=float(mu[0]), mu_minus=float(mu[1]),
               tau_plus_ms=16.8, tau_minus_ms=33.7, sigma=0.0, pairing=pairing, seed=0, w_max_us=w_max,
               existing_only=True, floor_fraction=1e-6, homeostasis="none", goals_hz=[], goal_hz=0.0,
               tau_rate_ms=1e5, beta=0.0, gamma=0.0, apply_at=1e-4)
    validate(cfg)
    w = torch.tensor(np.diag(w0), dtype=torch.float64)
    ctx = SimpleNamespace(weights=w, config=cfg, dt_ms=dt_ms, state=None, pre_spikes=None, post_spikes=None)
    state = initialize(ctx)
    for t in range(steps):
        ctx.weights, ctx.state = w, state
        ctx.pre_spikes = torch.tensor(pre[t][None, :], dtype=torch.float64)
        ctx.post_spikes = torch.tensor(post[t][None, :], dtype=torch.float64)
        delta, state = step(ctx)
        w = (w + delta).clamp(0.0, w_max)
    bench_cfg = dict(rule="stdp", a_plus=cfg["a_plus_us"], a_minus=cfg["a_minus_us"], mu_plus=cfg["mu_plus"],
                     mu_minus=cfg["mu_minus"], tau_plus_ms=16.8, tau_minus_ms=33.7, w_max=w_max, sigma=0.0,
                     pairing=pairing)
    bench = rules.run_stdp(bench_cfg, pre, post, w0)
    got = torch.diagonal(w).numpy()
    return float(np.abs(got - bench["w"]).max()), float(np.abs(bench["w"] - w0).max())
