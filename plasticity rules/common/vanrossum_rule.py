"""The full van Rossum, Bi & Turrigiano (2000) model as an snnlab CustomPlasticity.

snnlab's built-in NonlinearSTDP(mu_plus=0, mu_minus=1) reproduces the deterministic
part of van Rossum's Eqs. 1-2. It lacks two parts of the paper:

1. the multiplicative noise nu*w in every update (sigma = 0.015);
2. the restricted nearest-spike pairing ("only the first synaptic event after a
   given spike depresses the synapse ... potentiation analogously"), which NEST
   implements as stdp_nn_restr_synapse (Morrison et al. 2008, Fig. 7C).

This module adds both, through snnlab's documented extension point
(``snnlab.extensions.register_plasticity`` + ``snnlab.plasticity.CustomPlasticity``).
It can also run van Rossum's synaptic scaling (Eq. 3) in a form that does not
lose precision in float32 (see "Scaling" below).

STDP, per synapse (Delta t = t_post - t_pre):
    pre before post: w <- w + (c_p + nu w) exp(-Delta t / tau)
    post before pre: w <- w + (-c_d w + nu w) exp(+Delta t / tau),   nu ~ N(0, sigma^2)

Scaling, per postsynaptic cell (identical equations to snnlab's SynapticScaling):
    a <- a exp(-dt/tau_rate) + post * 1000/tau_rate      (Hz; a(0) = goal)
    e  = goal - a;   I <- I + dt_s e                     (I(0) = 0)
    ln w grows by ln(1 + dt_s (beta e + gamma I)) per step
The log-growth is summed per cell (Kahan-compensated, so float32 keeps it exact
to ~1e-7 of its value) and applied to every input of the cell once its size
reaches ``apply_at`` (default 1e-4). A single application then changes w by
much more than float32's resolution, so rounding cannot erase it, and all
inputs of a cell receive the same factor. snnlab's built-in SynapticScaling
instead adds dt_s (beta e + gamma I) w to w at every step, which rounds to zero
or to one unit in the last place at the paper's gains (notebook 03).

config keys
    c_p_us, c_d, tau_ms, sigma   STDP (paper: 1e-6 uS = 1 pS, 0.003, 20 ms, 0.015)
    pairing                      "restricted" (paper) or "all_to_all" (snnlab built-in)
    seed                         integer seed of the noise stream
    scaling                      bool; when False the scaling state is carried unused
    goal_hz, tau_rate_ms, beta, gamma, apply_at   scaling (paper: 20 Hz, 1e5 ms,
                                 4e-5 /s/Hz, 1e-7 /s^2/Hz); gamma = 0 is P-only control

Conventions: the same as snnlab's built-in rules. Presynaptic arrivals and
emitted postsynaptic spikes; same-step pairs do not pair; potentiation,
depression and the applied scaling of one step use the start-of-step weight;
snnlab then clips to [w_min, w_max]. Set w_max far above every weight: the paper
has no upper bound.

Float64 references: ``plasticity_reference.RestrictedSTDP`` (pairing="restricted")
or ``plasticity_reference.TraceSTDP`` ("all_to_all"), with a_plus = c_p,
a_minus = c_d * w_max, mu_plus = 0, mu_minus = 1, w_min = 0; and
``plasticity_reference.ScalingReference`` for the scaling.

Noise: each seed owns one torch.Generator in this process. Call
``reset_noise(seed)`` before a new trajectory to make it reproducible. The
generator is not part of snnlab's saved runtime state.
"""

from __future__ import annotations

import math

import torch

NAME = "daria.vanrossum2000/v2"
NO_SPIKE = 1.0e9  # age used before a cell's first spike; finite, as snnlab requires
STATE_UNITS = {
    "pre_age": "1",
    "post_age": "1",
    "pre_trace": "1",
    "post_trace": "1",
    "rate": "Hz",
    "integral": "1",
    "pending": "1",
    "pending_comp": "1",
}
SCALING_DEFAULTS = dict(
    scaling=False, goal_hz=20.0, tau_rate_ms=1e5, beta=4e-5, gamma=1e-7, apply_at=1e-4
)
_GENERATORS: dict[int, torch.Generator] = {}


def reset_noise(seed):
    """Start the noise stream of ``seed`` again from its beginning."""
    _GENERATORS[int(seed)] = torch.Generator().manual_seed(int(seed))


def _generator(seed):
    if int(seed) not in _GENERATORS:
        reset_noise(seed)
    return _GENERATORS[int(seed)]


def validate(config):
    required = {"c_p_us", "c_d", "tau_ms", "sigma", "pairing", "seed"} | set(
        SCALING_DEFAULTS
    )
    missing = required - set(config)
    if missing:
        raise ValueError(f"{NAME}: missing config {sorted(missing)}")
    if config["pairing"] not in {"restricted", "all_to_all"}:
        raise ValueError(f"{NAME}: pairing must be restricted or all_to_all")
    for key in ("c_p_us", "c_d", "sigma", "beta", "gamma"):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"{NAME}: {key} must be finite and nonnegative")
    for key in ("tau_ms", "tau_rate_ms", "goal_hz", "apply_at"):
        if not config[key] > 0:
            raise ValueError(f"{NAME}: {key} must be positive")


def initialize(ctx):
    """State per presynaptic and per postsynaptic cell; nothing per synapse."""
    w = ctx.weights
    n_pre, n_post = w.shape
    return {
        "pre_age": w.new_full((1, n_pre), NO_SPIKE),
        "post_age": w.new_full((1, n_post), NO_SPIKE),
        "pre_trace": w.new_zeros((1, n_pre)),
        "post_trace": w.new_zeros((1, n_post)),
        "rate": w.new_full((1, n_post), float(ctx.config["goal_hz"])),
        "integral": w.new_zeros((1, n_post)),
        "pending": w.new_zeros((1, n_post)),
        "pending_comp": w.new_zeros((1, n_post)),
    }


def _stdp(cfg, w, pre, post, age_pre, age_post, pre_trace, post_trace, dt_ms):
    tau, sigma = float(cfg["tau_ms"]), float(cfg["sigma"])
    c_p, c_d = float(cfg["c_p_us"]), float(cfg["c_d"])
    delta = torch.zeros_like(w)
    post_now = post.bool()  # [1, n_post]
    pre_now = pre.bool().T  # [n_pre, 1]
    if not (post_now.any() or pre_now.any()):
        return delta
    if sigma > 0:
        generator = _generator(cfg["seed"])
        nu_plus = sigma * torch.randn(w.shape, generator=generator, dtype=w.dtype)
        nu_minus = sigma * torch.randn(w.shape, generator=generator, dtype=w.dtype)
    else:
        nu_plus = nu_minus = torch.zeros_like(w)
    if cfg["pairing"] == "restricted":
        lag_pre = age_pre.T  # [n_pre, 1]
        has_pre = lag_pre < 0.5 * NO_SPIKE
        has_post = age_post < 0.5 * NO_SPIKE
        # Potentiation: this post spike with the latest earlier pre arrival,
        # if that arrival is not earlier than the previous post spike.
        potentiate = post_now & has_pre & (lag_pre <= age_post)
        kernel_plus = torch.exp(-lag_pre * dt_ms / tau)
        # Depression: this pre arrival with the latest earlier post spike,
        # if that spike is not earlier than the previous pre arrival.
        depress = pre_now & has_post & (age_post <= lag_pre)
        kernel_minus = torch.exp(-age_post * dt_ms / tau)
        delta = delta + potentiate.to(w.dtype) * kernel_plus * (c_p + nu_plus * w)
        delta = delta + depress.to(w.dtype) * kernel_minus * (-c_d * w + nu_minus * w)
    else:
        delta = delta + pre_trace.T * post_now.to(w.dtype) * (c_p + nu_plus * w)
        delta = delta + pre_now.to(w.dtype) * post_trace * (-c_d * w + nu_minus * w)
    return delta


def _scaling(cfg, w, post, state, dt_ms):
    """Proportional-integral scaling with deferred, exact application."""
    tau_rate = float(cfg["tau_rate_ms"])
    dt_s = dt_ms / 1000.0
    rate = state["rate"] * math.exp(-dt_ms / tau_rate) + post * (1000.0 / tau_rate)
    error = float(cfg["goal_hz"]) - rate
    integral = state["integral"] + dt_s * error
    growth = torch.log1p(
        dt_s * (float(cfg["beta"]) * error + float(cfg["gamma"]) * integral)
    )
    # Kahan summation of the log-growth (float32 safe).
    y = growth - state["pending_comp"]
    total = state["pending"] + y
    comp = (total - state["pending"]) - y
    apply = total.abs() >= float(cfg["apply_at"])
    applied = torch.where(apply, total, torch.zeros_like(total))
    delta = w * torch.expm1(applied)  # [n_pre, n_post] via broadcasting
    pending = total - applied
    comp = torch.where(apply, torch.zeros_like(comp), comp)
    return delta, dict(rate=rate, integral=integral, pending=pending, pending_comp=comp)


def step(ctx):
    """One time step. Returns (weight_delta, new_state)."""
    cfg = ctx.config
    w = ctx.weights  # [n_pre, n_post]
    pre = ctx.pre_spikes  # [1, n_pre] arrivals in this step
    post = ctx.post_spikes  # [1, n_post] emitted in this step
    state = ctx.state

    # Steps since each cell's latest spike strictly before this step.
    age_pre = (state["pre_age"] + 1.0).clamp(max=NO_SPIKE)
    age_post = (state["post_age"] + 1.0).clamp(max=NO_SPIKE)
    decay = math.exp(-ctx.dt_ms / float(cfg["tau_ms"]))
    pre_trace = state["pre_trace"] * decay  # all-to-all traces, read before jumps
    post_trace = state["post_trace"] * decay

    delta = _stdp(
        cfg, w, pre, post, age_pre, age_post, pre_trace, post_trace, ctx.dt_ms
    )
    new_state = {
        "pre_age": torch.where(pre.bool(), torch.zeros_like(age_pre), age_pre),
        "post_age": torch.where(post.bool(), torch.zeros_like(age_post), age_post),
        "pre_trace": pre_trace + pre,
        "post_trace": post_trace + post,
    }
    if cfg["scaling"]:
        scale_delta, scale_state = _scaling(cfg, w, post, state, ctx.dt_ms)
        delta = delta + scale_delta
        new_state.update(scale_state)
    else:
        new_state.update(
            {k: state[k] for k in ("rate", "integral", "pending", "pending_comp")}
        )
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


def rule(*, c_p_us, c_d, tau_ms, sigma, pairing, seed, w_max_us, scaling=None):
    """A CustomPlasticity for one projection (registers the rule if needed).

    scaling: None (STDP only) or a dict with goal_hz, tau_rate_ms, beta, gamma and
    optionally apply_at.
    """
    from snnlab import lang
    from snnlab.plasticity import CustomPlasticity

    register()
    config = dict(
        c_p_us=float(c_p_us),
        c_d=float(c_d),
        tau_ms=float(tau_ms),
        sigma=float(sigma),
        pairing=str(pairing),
        seed=int(seed),
        **SCALING_DEFAULTS,
    )
    if scaling is not None:
        unknown = set(scaling) - set(SCALING_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown scaling keys {sorted(unknown)}")
        config.update({k: float(v) for k, v in scaling.items()}, scaling=True)
    return CustomPlasticity(
        definition=NAME, w_min=0.0 * lang.uS, w_max=w_max_us * lang.uS, config=config
    )


def compressed_scaling(k, *, goal_hz=20.0, integral=True, apply_at=1e-4):
    """Van Rossum's scaling run k times faster: tau/k, k*beta, k^2*gamma."""
    return dict(
        goal_hz=goal_hz,
        tau_rate_ms=1e5 / k,
        beta=4e-5 * k,
        gamma=(1e-7 * k**2) if integral else 0.0,
        apply_at=apply_at,
    )
