"""Graupner & Brunel (2012) with the paper's synaptic strength, per synapse.

snnlab's ``CalciumPlasticity`` computes the paper's Eq. 1 without noise (checked in
notebook 1.8), with two choices that do not fit a trained network:

1. Efficacy is the weight on one global scale, w = w_min + rho (w_max - w_min).
   With w_max at the largest trained weight, every active synapse is driven
   towards rho ~ 0.5, i.e. several times the typical trained weight, and zero
   weights grow.
2. The presynaptic calcium delay D is the projection's transmission delay. In a
   network the EPSP is then delayed too, so the spike it causes moves with the
   calcium, which cancels the timing D models.

This rule keeps snnlab's equations and discretisation for c and rho exactly and
changes only these two choices, following the paper's Methods:

1. Synaptic strength w = w0 + rho (w1 - w0), with w1 = b w0, per synapse. A
   trained weight is the mean strength of its synapse at rho0 = 1 - beta (the
   paper's initial UP fraction; 0.5): w0 = w_trained / (1 + (b - 1) rho0). Each
   weight can therefore move between w0 and b w0 (0.35x to 1.7x its trained
   value for b = 5.4), a zero weight stays zero, and the trained structure is
   kept. w0 is not stored: it is recovered each step as w / (1 + (b - 1) rho).
2. The calcium delay is internal: presynaptic arrivals enter a queue of
   ``delay_steps`` steps before they raise c; transmission is unchanged.

Per step (as ``snnlab.sim.runtime.plasticity_rules._calcium``):
    c   <- c exp(-dt/tau_Ca) + C_pre * pre(t - D) + C_post * post
    rho <- clip(rho + dt/tau [rho(1-rho)(rho-rho*) + gamma_p(1-rho)[c > theta_p]
                               - gamma_d rho [c > theta_d]], 0, 1)
    w   <- w0 (1 + (b - 1) rho)
No noise (as snnlab). Notebook 1.9 checks rho against snnlab's built-in rule.
"""

from __future__ import annotations

import math

import torch

NAME = "daria.calcium_two_state/v1"
STATE_UNITS = {"calcium": "1", "rho": "1", "queue": "1"}
KEYS = (
    "tau_calcium",
    "tau_weight",
    "c_pre",
    "c_post",
    "theta_d",
    "theta_p",
    "gamma_d",
    "gamma_p",
    "rho_star",
    "b",
    "rho0",
    "delay_steps",
)


def validate(config):
    missing = set(KEYS) - set(config)
    if missing:
        raise ValueError(f"{NAME}: missing config {sorted(missing)}")
    for key in ("tau_calcium", "tau_weight"):
        if not config[key] > 0:
            raise ValueError(f"{NAME}: {key} must be positive")
    if not (config["theta_d"] > 0 and config["theta_p"] > 0):
        raise ValueError(f"{NAME}: thresholds must be positive")
    if not config["b"] > 1:
        raise ValueError(f"{NAME}: b = w1/w0 must exceed 1")
    if not 0 <= config["rho0"] <= 1 or not 0 < config["rho_star"] < 1:
        raise ValueError(f"{NAME}: rho0 in [0, 1] and rho* in (0, 1) required")
    if int(config["delay_steps"]) < 0:
        raise ValueError(f"{NAME}: delay_steps must be nonnegative")


# Continuing a run from saved weights (part 5's 50-s segments): rho is not in snnlab's checkpoint, but it follows
# from the weights, rho = (w / w0 - 1) / (b - 1), with w0 = w_trained / (1 + (b - 1) rho0) fixed per synapse.
# A caller sets INITIAL_RHO and INITIAL_WEIGHTS (arrays shaped like the X -> E weights it saved) before the run and
# back to None after; initialize checks that the rule starts from exactly those weights (same zeros, one unit factor,
# either orientation), orients rho like them and counts the restore in RESTORED. None (the default): rho0 on every
# existing synapse, as before.
INITIAL_RHO = None
INITIAL_WEIGHTS = None
RESTORED = 0


def _same_weights(a, b):
    """True if a and b hold the same weights up to one unit factor (and the same zeros)."""
    if a.shape != b.shape or not torch.equal(a > 0, b > 0):
        return False
    m = a > 0
    if not bool(m.any()):
        return True
    r = a[m].double() / b[m].double()
    return float((r.max() - r.min()) / r.mean()) < 1e-3


def _restored_rho(w):
    global RESTORED
    rho = torch.as_tensor(INITIAL_RHO, dtype=w.dtype, device=w.device)
    given = torch.as_tensor(INITIAL_WEIGHTS, dtype=w.dtype, device=w.device)
    if _same_weights(w, given):
        pass
    elif _same_weights(w, given.T):
        rho = rho.T
    else:
        raise RuntimeError(f"{NAME}: the rule does not start from the weights the restored rho belongs to")
    RESTORED += 1
    return torch.where(w > 0, rho.clamp(0.0, 1.0), torch.zeros_like(w))


def initialize(ctx):
    w = ctx.weights
    cfg = ctx.config
    if INITIAL_RHO is not None:
        rho = _restored_rho(w)
    else:
        rho = torch.where(
            w > 0, torch.full_like(w, float(cfg["rho0"])), torch.zeros_like(w)
        )
    depth = max(int(cfg["delay_steps"]), 1)
    return {
        "calcium": torch.zeros_like(w),
        "rho": rho,
        "queue": w.new_zeros((depth, w.shape[0])),
    }


def step(ctx):
    cfg = ctx.config
    w = ctx.weights
    pre = ctx.pre_spikes  # [1, n_pre]
    post = ctx.post_spikes  # [1, n_post]
    state = ctx.state
    dt_ms = ctx.dt_ms

    queue = state["queue"]
    if int(cfg["delay_steps"]) > 0:
        arrival = queue[:1]  # pushed delay_steps steps ago
        queue = torch.cat([queue[1:], pre], dim=0)
    else:
        arrival = pre
    calcium = state["calcium"] * math.exp(-dt_ms / float(cfg["tau_calcium"]))
    calcium = calcium + float(cfg["c_pre"]) * arrival.T + float(cfg["c_post"]) * post

    rho = state["rho"]
    drift = rho * (1 - rho) * (rho - float(cfg["rho_star"]))
    drift = drift + float(cfg["gamma_p"]) * (1 - rho) * (
        calcium > float(cfg["theta_p"])
    )
    drift = drift - float(cfg["gamma_d"]) * rho * (calcium > float(cfg["theta_d"]))
    new_rho = (rho + dt_ms / float(cfg["tau_weight"]) * drift).clamp(0.0, 1.0)

    scale = float(cfg["b"]) - 1.0
    w0 = w / (1.0 + scale * rho)  # zero weights give w0 = 0: they never change
    delta = w0 * scale * (new_rho - rho)
    return delta, {"calcium": calcium, "rho": new_rho, "queue": queue}


def register():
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


def rule(params, *, dt_ms, w_max_us, rho0=None):
    """A CustomPlasticity from a Graupner-Brunel set (plasticity_reference tables).

    params: one of plasticity_reference.GB_TABLE_S1 / GB_TABLE_S2 (ms units),
    including delay_ms, beta and b. rho0 defaults to 1 - beta. w_max_us must
    exceed every reachable weight, b / (1 + (b - 1) rho0) x the largest one.
    """
    from snnlab import lang
    from snnlab.plasticity import CustomPlasticity

    register()
    config = {k: float(params[k]) for k in KEYS if k in params}
    config["rho0"] = float(1 - params["beta"] if rho0 is None else rho0)
    config["delay_steps"] = int(round(params["delay_ms"] / dt_ms))
    return CustomPlasticity(
        definition=NAME, w_min=0.0 * lang.uS, w_max=w_max_us * lang.uS, config=config
    )


def reachable_factor(params, rho0=None):
    """Largest weight / trained weight the rule can reach: b / (1 + (b - 1) rho0)."""
    rho0 = 1 - params["beta"] if rho0 is None else rho0
    return params["b"] / (1 + (params["b"] - 1) * rho0)
