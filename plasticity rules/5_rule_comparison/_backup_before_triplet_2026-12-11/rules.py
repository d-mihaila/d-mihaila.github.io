"""Part 5 — the plasticity rules: every formula in one place.

Three rules act on the plastic projection X -> E (784 inputs -> 1024 E cells) of the trained PING
and COBA networks. This file states them, gives float64 NumPy versions for one synapse or many
independent copies (the two-cell bench: Figure 1 and the calcium fit), and builds them for the
networks (snnlab), where the validated implementations of section 3 do the work:
common/network_rules.py (both STDP rules, ADS) and common/calcium_rule.py (calcium).

Conventions (as in the networks; dt = 0.1 ms)
    Delta t = t_post - t_pre, K(Delta t) = exp(-|Delta t| / tau), tau = 20 ms.
    A presynaptic spike is its arrival at the synapse (X -> E has no transmission delay).
    Spikes in the same step never pair. Potentiation and depression of one step both use the
    weight at the start of the step. Existing synapses only: a trained zero stays zero, and an
    existing weight never falls below 1e-6 w_max (it is never lost). Weights are clipped to
    [0, w_max].

Pairing: NEAREST SPIKE for both STDP rules (part 5's change; part 4 ran Gütig all-to-all)
    "restricted" nearest-spike pairing (NEST's stdp_nn_restr_synapse, van Rossum et al. 2000):
    a post spike pairs only with the latest pre spike before it, and only if that pre spike came
    after the previous post spike; a pre spike pairs likewise with the latest post spike. So each
    spike takes part in at most one potentiation and one depression.

1. van Rossum, Bi & Turrigiano (2000)
    pre before post:   dw = K(Dt) [ c_p      + nu w ]
    post before pre:   dw = K(Dt) [ -c_d w   + nu w ],   nu ~ N(0, sigma^2), a fresh draw per update
    Potentiation is additive, depression multiplicative: under uncorrelated pairs the weight
    settles where c_p = c_d w, i.e. at w_target = c_p / c_d. Part 5 runs it without noise.
    In the shared form below: a_plus = c_p, mu_plus = 0; a_minus = c_d w_max, mu_minus = 1.

    + activity-dependent scaling (ADS, his Eq. 3), one sensor per E cell:
        tau_a da/dt = -a + sum_spikes delta(t - t_k)     (a in Hz: jumps by 1000/tau_a per spike)
        dw/dt = beta w (a_goal - a) + gamma w int_0^t (a_goal - a) dt'
    Every input of a cell is multiplied by the same factor. In the networks the factor is applied
    in steps of 1e-4 in log (float32-safe, network_rules._homeostasis).

2. Gütig, Aharonov, Rotter & Sompolinsky (2003)
    w_hat = w / w_max
    pre before post:   dw =  lambda w_max (1 - w_hat)^mu        K(Dt)
    post before pre:   dw = -lambda w_max alpha w_hat^mu        K(Dt)
    No noise. Under uncorrelated pairs the weight settles at w_hat* = 1 / (1 + alpha^(1/mu)).
    In the shared form: a_plus = lambda w_max, a_minus = alpha lambda w_max, mu_plus = mu_minus = mu.

Shared STDP form (snnlab's NonlinearSTDP + van Rossum's noise; network_rules.py):
    pre before post:   dw = K(Dt) [ a_plus  (1 - w_hat)^mu_plus  + nu w ]
    post before pre:   dw = K(Dt) [ -a_minus w_hat^mu_minus       + nu w ]

3. Graupner & Brunel (2012), calcium (part 5 runs two fitted sets: parameters.py, section 3)
    c   jumps by C_pre a delay D after each pre spike and by C_post at each post spike;
        decays with tau_Ca
    tau drho/dt = rho (1 - rho)(rho - rho*) + gamma_p (1 - rho) [c > theta_p] - gamma_d rho [c > theta_d]
        (the paper's Eq. 1 without its noise term; rho* = 0.5)
    w   = w0 (1 + (b - 1) rho), w0 per synapse from its trained weight at rho0 = 1 - beta:
        w0 = w_trained / (1 + (b - 1) rho0), so a weight stays between w0 and b w0
        (0.31x to 1.69x its trained value for b = 5.41, rho0 = 0.5)
    It has no fixed point at a chosen weight: it changes each weight by a bounded factor.
"""

from __future__ import annotations

import math
import sys

import numpy as np

DT_MS = 0.1
TAU_STDP_MS = 20.0
PAIRING = "restricted"  # nearest spike, both STDP rules
FLOOR_FRACTION = 1e-6


# ---------------------------------------------------------------------------
# STDP: the shared form, and each rule in it
# ---------------------------------------------------------------------------


def vanrossum_stdp(p):
    """Shared STDP form of van Rossum's rule from its parameters
    (c_p_us, c_d, tau_ms, w_max_us, sigma; parameters.vanrossum)."""
    return dict(rule="stdp", a_plus=p["c_p_us"], a_minus=p["c_d"] * p["w_max_us"], mu_plus=0.0, mu_minus=1.0,
                tau_ms=p["tau_ms"], w_max=p["w_max_us"], sigma=p.get("sigma", 0.0), pairing=p.get("pairing", PAIRING))


def gutig_stdp(p, lam_factor=1.0):
    """Shared STDP form of Gütig's rule (lam, alpha, mu, tau_ms, w_max_us; parameters.gutig)."""
    lam = p["lam"] * lam_factor
    return dict(rule="stdp", a_plus=lam * p["w_max_us"], a_minus=p["alpha"] * lam * p["w_max_us"],
                mu_plus=p["mu"], mu_minus=p["mu"], tau_ms=p["tau_ms"], w_max=p["w_max_us"], sigma=0.0,
                pairing=p.get("pairing", PAIRING))


def stdp_pair_change(cfg, w, dt_ms):
    """Deterministic change (uS) of one isolated pair at weight w; dt = t_post - t_pre.

    One pair with nothing before it, so the pairing scheme does not matter; dt = 0 gives 0."""
    w = np.asarray(w, dtype=float)
    dt_ms = np.asarray(dt_ms, dtype=float)
    k = np.exp(-np.abs(dt_ms) / cfg["tau_ms"])
    w_hat = np.clip(w / cfg["w_max"], 0, 1)
    up = cfg["a_plus"] * ((1 - w_hat) ** cfg["mu_plus"] if cfg["mu_plus"] else 1.0)
    down = cfg["a_minus"] * w_hat ** cfg["mu_minus"]
    return np.where(dt_ms > 0, k * up, np.where(dt_ms < 0, -k * down, 0.0))


def stdp_fixed_point(cfg):
    """The weight (uS) at which one pre-post and one post-pre pair at the same |Dt| cancel."""
    if cfg["mu_plus"] == 0 and cfg["mu_minus"] == 1:  # van Rossum: c_p = c_d w
        return cfg["a_plus"] / cfg["a_minus"] * cfg["w_max"]
    alpha = cfg["a_minus"] / cfg["a_plus"]
    return cfg["w_max"] / (1 + alpha ** (1 / cfg["mu_minus"]))


def run_stdp(cfg, pre, post, w0, *, rng=None):
    """Either STDP rule on n independent synapses (one pre and one post train per column).

    pre, post: bool [steps, n]; w0: scalar or [n] (uS). Event driven (only steps with a spike are
    visited); restricted (nearest-spike) or all_to_all pairing as cfg['pairing']. Returns dict(w,
    up, down, noise) with the summed deterministic potentiation (>= 0), depression (<= 0) and noise.
    Same conventions as common/network_rules.py (4_rule_comparison/speed_match.py checks them)."""
    steps, n = pre.shape
    w = np.broadcast_to(np.asarray(w0, float), (n,)).copy()
    present = w > 0
    tau, w_max = cfg["tau_ms"], cfg["w_max"]
    a_plus, a_minus, mu_p, mu_m, sigma = cfg["a_plus"], cfg["a_minus"], cfg["mu_plus"], cfg["mu_minus"], cfg["sigma"]
    restricted = cfg["pairing"] == "restricted"
    if sigma > 0 and rng is None:
        rng = np.random.default_rng(0)
    floor = FLOOR_FRACTION * w_max
    never = -(10**12)
    last_pre = np.full(n, never, np.int64)
    last_post = np.full(n, never, np.int64)
    pre_trace, pre_seen = np.zeros(n), np.zeros(n, np.int64)
    post_trace, post_seen = np.zeros(n), np.zeros(n, np.int64)
    up, down, noise = np.zeros(n), np.zeros(n), np.zeros(n)
    for t in np.flatnonzero(pre.any(axis=1) | post.any(axis=1)):
        q = np.flatnonzero(post[t])  # cells that fire now
        r = np.flatnonzero(pre[t])  # inputs that arrive now
        w_start = w.copy()
        d_q = d_r = None
        if q.size:
            if restricted:
                lag = t - last_pre[q]
                ok = (last_pre[q] > never) & (lag <= t - last_post[q])
                amp = np.where(ok, np.exp(-lag * DT_MS / tau), 0.0)
            else:
                amp = pre_trace[q] * np.exp(-(t - pre_seen[q]) * DT_MS / tau)
            wq = w_start[q]
            det = amp * a_plus * (np.clip(1 - wq / w_max, 0, 1) ** mu_p if mu_p else 1.0)
            up[q] += det
            d_q = det.copy()
            if sigma > 0:
                nz = amp * sigma * rng.standard_normal(q.size) * wq
                d_q += nz
                noise[q] += nz
        if r.size:
            if restricted:
                age = t - last_post[r]
                ok = (last_post[r] > never) & (age <= t - last_pre[r])
                amp = np.where(ok, np.exp(-age * DT_MS / tau), 0.0)
            else:
                amp = post_trace[r] * np.exp(-(t - post_seen[r]) * DT_MS / tau)
            wr = w_start[r]
            factor = np.clip(wr / w_max, 0, 1)
            det = -amp * a_minus * (factor if mu_m == 1.0 else factor**mu_m)
            down[r] += det
            d_r = det.copy()
            if sigma > 0:
                nz = amp * sigma * rng.standard_normal(r.size) * wr
                d_r += nz
                noise[r] += nz
        touched = np.union1d(q, r)
        delta = np.zeros(touched.size)
        if d_q is not None:
            delta[np.searchsorted(touched, q)] += d_q
        if d_r is not None:
            delta[np.searchsorted(touched, r)] += d_r
        wt = w_start[touched]
        delta = np.where(present[touched], np.maximum(delta, floor - wt), 0.0)
        w[touched] = np.clip(wt + delta, 0.0, w_max)
        if r.size:
            pre_trace[r] = pre_trace[r] * np.exp(-(t - pre_seen[r]) * DT_MS / tau) + 1.0
            pre_seen[r] = t
            last_pre[r] = t
        if q.size:
            post_trace[q] = post_trace[q] * np.exp(-(t - post_seen[q]) * DT_MS / tau) + 1.0
            post_seen[q] = t
            last_post[q] = t
    return dict(w=w, up=up, down=down, noise=noise)


# ---------------------------------------------------------------------------
# Calcium (Graupner & Brunel)
# ---------------------------------------------------------------------------


def rho0_of(p):
    return 1.0 - p["beta"]


def reachable_factors(p, rho0=None):
    """(smallest, largest) weight / trained weight the calcium rule can reach."""
    rho0 = rho0_of(p) if rho0 is None else rho0
    return 1.0 / (1 + (p["b"] - 1) * rho0), p["b"] / (1 + (p["b"] - 1) * rho0)


def _phases(theta_p, theta_d, t_first, a_first, t_second, a_second, tau):
    """Durations (ms) of the calcium phases of two exponential transients (continuous time), in order:
    first transient alone: above both thresholds, then above theta_d only (until the second arrives);
    after the second: above both, then above theta_d only. Needs theta_p > theta_d."""
    gap = t_second - t_first
    log = lambda a, th: np.where(a > th, tau * np.log(np.maximum(a, 1e-300) / th), 0.0)  # noqa: E731
    both1 = np.minimum(gap, log(a_first, theta_p))
    d1 = np.minimum(gap, log(a_first, theta_d)) - both1
    peak = a_first * np.exp(-gap / tau) + a_second
    both2 = log(peak, theta_p)
    d2 = log(peak, theta_d) - both2
    return (both1, d1, both2, d2)


def _rho_after(p, rho, phases):
    """rho after the phases, exactly. Above both thresholds tau drho/dt = gamma_p (1 - rho) - gamma_d rho
    (relaxation to gamma_p / (gamma_p + gamma_d)); above theta_d only tau drho/dt = -gamma_d rho. The
    cubic term is left out: over a few tens of ms it moves rho by < 1e-6 (and is 0 at rho = rho* = 0.5)."""
    g_p, g_d, tau = p["gamma_p"], p["gamma_d"], p["tau_weight"]
    rbar = g_p / (g_p + g_d)
    both1, d1, both2, d2 = phases
    for both, d_only in ((both1, d1), (both2, d2)):
        rho = rbar + (rho - rbar) * np.exp(-(g_p + g_d) * both / tau)
        rho = rho * np.exp(-g_d * d_only / tau)
    return rho


def calcium_pair_phases(p, dt_ms):
    """The calcium phases of one pair: pre at 0 (its calcium at D), post at dt."""
    dt_ms = np.asarray(dt_ms, dtype=float)
    t_pre = np.full_like(dt_ms, p["delay_ms"])
    pre_first = t_pre <= dt_ms
    t1 = np.where(pre_first, t_pre, dt_ms)
    a1 = np.where(pre_first, p["c_pre"], p["c_post"])
    t2 = np.where(pre_first, dt_ms, t_pre)
    a2 = np.where(pre_first, p["c_post"], p["c_pre"])
    return _phases(p["theta_p"], p["theta_d"], t1, a1, t2, a2, p["tau_calcium"])


def calcium_pair_change(p, dt_ms, *, rho0=None):
    """Relative weight change (w_after / w_before - 1) of one isolated pair, in continuous time.

    Exact for the threshold terms (the phases above theta_p and theta_d are solved in closed form); the
    notebook checks it against the discrete rule (run_calcium)."""
    rho0 = rho0_of(p) if rho0 is None else rho0
    rho = _rho_after(p, np.full(np.shape(dt_ms), rho0, dtype=float), calcium_pair_phases(p, dt_ms))
    s = p["b"] - 1.0
    return s * (rho - rho0) / (1 + s * rho0)


def _single(p, amp):
    zero = np.zeros(1)
    return _phases(p["theta_p"], p["theta_d"], zero, np.array([amp]), zero + 1e9, zero, p["tau_calcium"])


def isolated_spike_change(p, *, rho0=None, dt_ms=DT_MS, discrete=True):
    """Relative change from one isolated pre spike and from one isolated post spike, exactly:
    in the rule as it runs (discrete=True, steps of dt_ms) or in continuous time."""
    rho0 = rho0_of(p) if rho0 is None else rho0
    s = p["b"] - 1.0
    out = {}
    for name, amp in (("pre", p["c_pre"]), ("post", p["c_post"])):
        if discrete:
            n_p = steps_above(amp, p["theta_p"], p["tau_calcium"], dt_ms)
            n_d = steps_above(amp, p["theta_d"], p["tau_calcium"], dt_ms)
            a, g_p, g_d = dt_ms / p["tau_weight"], p["gamma_p"], p["gamma_d"]
            rbar = g_p / (g_p + g_d)
            rho = (rbar + (rho0 - rbar) * (1 - a * (g_p + g_d)) ** n_p) * (1 - a * g_d) ** (n_d - n_p)
        else:
            rho = _rho_after(p, np.array([rho0]), _single(p, amp))[0]
        out[name] = float(s * (rho - rho0) / (1 + s * rho0))
    return out


def steps_above(amp, theta, tau_ms, dt_ms=DT_MS):
    """Steps that one isolated transient of amplitude amp spends above theta in the discrete rule
    (c = amp e^(-k dt / tau) at steps k = 0, 1, ...; the step of the spike counts)."""
    if amp <= theta:
        return 0
    x = tau_ms * math.log(amp / theta) / dt_ms
    return int(math.ceil(x)) if x != int(x) else int(x)


def balanced_gamma_d(p, *, rho0=None, dt_ms=DT_MS, discrete=True):
    """The gamma_d for which one isolated post spike leaves rho (and the weight) unchanged, exactly.

    discrete=True: in the rule as the networks run it (steps of dt_ms; run_calcium, calcium_rule.py),
    where the time above each threshold is a whole number of steps. discrete=False: in continuous time
    (smooth in the parameters; used inside the fit, which then sets the discrete value once)."""
    rho0 = rho0_of(p) if rho0 is None else rho0
    g_p = p["gamma_p"]
    if discrete:
        n_p = steps_above(p["c_post"], p["theta_p"], p["tau_calcium"], dt_ms)
        n_d = steps_above(p["c_post"], p["theta_d"], p["tau_calcium"], dt_ms)
        a = dt_ms / p["tau_weight"]

        def rho_end(g_d):  # n_p Euler steps above both thresholds, then n_d - n_p above theta_d only
            rbar = g_p / (g_p + g_d)
            r = rbar + (rho0 - rbar) * (1 - a * (g_p + g_d)) ** n_p
            return r * (1 - a * g_d) ** (n_d - n_p)

        hi = min(1e9, 0.999 / a - g_p)  # keep every Euler factor positive
    else:
        phases = _single(p, p["c_post"])

        def rho_end(g_d):
            return _rho_after(dict(p, gamma_d=g_d), np.array([rho0]), phases)[0]

        hi = 1e9
    lo = 1e-6  # rho after the spike falls monotonically with gamma_d
    for _ in range(300):
        mid = math.sqrt(lo * hi)
        if rho_end(mid) > rho0:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-13:
            break
    return math.sqrt(lo * hi)


def run_calcium(p, pre, post, w0, *, rho0=None):
    """The calcium rule on n independent synapses, step by step (= common/calcium_rule.step).

    pre, post: bool [steps, n]; w0: trained weight(s) (uS). The pre calcium enters
    round(D / dt) steps after the pre spike. Returns dict(w, rho, time_above_p_ms, time_above_d_ms)."""
    rho0 = rho0_of(p) if rho0 is None else rho0
    steps, n = pre.shape
    w = np.broadcast_to(np.asarray(w0, float), (n,)).copy()
    rho = np.where(w > 0, rho0, 0.0)
    c = np.zeros(n)
    d = int(round(p["delay_ms"] / DT_MS))
    decay = math.exp(-DT_MS / p["tau_calcium"])
    s = p["b"] - 1.0
    rate = DT_MS / p["tau_weight"]
    above_p, above_d = np.zeros(n), np.zeros(n)
    pre_f, post_f = pre.astype(float), post.astype(float)
    for t in range(steps):
        c *= decay
        if t >= d:
            c += p["c_pre"] * pre_f[t - d]
        c += p["c_post"] * post_f[t]
        hp, hd = c > p["theta_p"], c > p["theta_d"]
        above_p += hp
        above_d += hd
        drift = rho * (1 - rho) * (rho - p["rho_star"]) + p["gamma_p"] * (1 - rho) * hp - p["gamma_d"] * rho * hd
        new_rho = np.clip(rho + rate * drift, 0.0, 1.0)
        w = w + w / (1.0 + s * rho) * s * (new_rho - rho)
        rho = new_rho
    return dict(w=w, rho=rho, time_above_p_ms=above_p * DT_MS, time_above_d_ms=above_d * DT_MS)


def poisson_times(rate_hz, seconds, n, rng):
    """n independent Poisson trains as sorted spike times (ms) in [0, seconds)."""
    return [np.sort(rng.uniform(0, seconds * 1000.0, rng.poisson(rate_hz * seconds))) for _ in range(n)]


def calcium_drift(p, pre_ms, post_ms, seconds, *, rho0=None):
    """Mean relative weight change per second (w / w0 - 1 per s) of n synapses, in continuous time.

    pre_ms, post_ms: lists of spike-time arrays (ms), one pre and one post train per synapse. Every
    calcium transient is summed exactly, and rho is advanced exactly through each phase above theta_p and
    theta_d (no cubic term: it moves rho by < 1e-4 in a few seconds). Smooth in the parameters, so the
    fits use it; run_calcium is the rule as it runs (the notebook compares the two)."""
    rho0 = rho0_of(p) if rho0 is None else rho0
    n, tau = len(pre_ms), p["tau_calcium"]
    times, amps = [], []
    for pre, post in zip(pre_ms, post_ms):
        t = np.r_[np.asarray(pre, float) + p["delay_ms"], np.asarray(post, float)]
        a = np.r_[np.full(len(pre), p["c_pre"]), np.full(len(post), p["c_post"])]
        order = np.argsort(t, kind="stable")
        times.append(t[order])
        amps.append(a[order])
    m = max((len(t) for t in times), default=0) + 1
    T = np.full((n, m), np.inf)
    A = np.zeros((n, m))
    for j in range(n):
        T[j, : len(times[j])] = times[j]
        A[j, : len(amps[j])] = amps[j]
    rho, c, t_prev = np.full(n, rho0), np.zeros(n), np.zeros(n)
    with np.errstate(invalid="ignore"):
        for k in range(m - 1):
            real = np.isfinite(T[:, k])
            c = np.where(real, c * np.exp(-np.where(real, T[:, k] - t_prev, 0.0) / tau) + A[:, k], c)
            gap = np.where(real, np.where(np.isfinite(T[:, k + 1]), T[:, k + 1] - T[:, k], np.inf), 0.0)
            log = lambda th: np.where(c > th, tau * np.log(np.maximum(c, 1e-300) / th), 0.0)  # noqa: E731
            both = np.minimum(gap, log(p["theta_p"]))
            d_only = np.minimum(gap, log(p["theta_d"])) - both
            rho = _rho_after(p, rho, (both, d_only, np.zeros(n), np.zeros(n)))
            t_prev = np.where(real, T[:, k], t_prev)
    s = p["b"] - 1.0
    return float(((1 + s * rho) / (1 + s * rho0) - 1).mean() / seconds)


# ---------------------------------------------------------------------------
# Spike trains for the bench: bool [steps, n], one column per independent synapse
# ---------------------------------------------------------------------------


def steps_of(ms):
    return int(round(ms / DT_MS))


def pair_columns(dts_ms, *, t0_ms=150.0, tail_ms=600.0):
    """One isolated pair per column: pre at t0, post at t0 + dt. Returns (pre, post)."""
    dts = np.asarray(dts_ms, float)
    t0 = steps_of(t0_ms)
    steps = t0 + steps_of(max(0.0, dts.max())) + steps_of(tail_ms)
    pre = np.zeros((steps, dts.size), bool)
    post = np.zeros((steps, dts.size), bool)
    cols = np.arange(dts.size)
    pre[t0, cols] = True
    post[t0 + np.rint(dts / DT_MS).astype(int), cols] = True
    return pre, post


def poisson_trains(rate_hz, steps, n, rng):
    """Bernoulli trains with probability rate dt per step (snnlab's encoder); rate scalar or per column."""
    prob = np.broadcast_to(np.asarray(rate_hz, float) * DT_MS / 1000.0, (n,))
    return rng.random((steps, n)) < prob[None, :]


# ---------------------------------------------------------------------------
# The networks (snnlab): the validated implementations of section 3
# ---------------------------------------------------------------------------


def network_plasticity(params, *, goals_hz=None, seed=0, dt_ms=DT_MS):
    """snnlab Plasticity on input_to_E for one variant's parameters (parameters.variant_params).

    params["rule"]: "vanrossum", "gutig" or "calcium"; params["homeostasis"]: "none" or "cell"
    (van Rossum + ADS; needs goals_hz, one goal per E cell). Needs snnlab and torch."""
    if str(_common()) not in sys.path:
        sys.path.insert(0, str(_common()))
    import calcium_rule
    import network_rules as nr
    from snnlab.plasticity import Plasticity

    rule = params["rule"]
    if rule == "calcium":
        ca = params["calcium"]
        made = calcium_rule.rule(ca["params"], dt_ms=dt_ms, w_max_us=ca["w_max_us"], rho0=ca["rho0"])
        return Plasticity(rules={"input_to_E": made})
    common = dict(existing_only=params["existing_only"], seed=seed, floor_fraction=FLOOR_FRACTION)
    if params.get("homeostasis", "none") != "none":
        if params["homeostasis"] != "cell" or goals_hz is None:
            raise ValueError("ADS runs per cell and needs every cell's goal (goals_hz)")
        common.update(params["scaling"], homeostasis="cell", goals_hz=[float(g) for g in goals_hz])
    if rule == "vanrossum":
        p = params["vanrossum"]
        made = nr.vanrossum(c_p_us=p["c_p_us"], c_d=p["c_d"], tau_ms=p["tau_ms"], w_max_us=p["w_max_us"],
                            sigma=p["sigma"], pairing=p["pairing"], **common)
    elif rule == "gutig":
        p = params["gutig"]
        made = nr.gutig(lam=p["lam"], alpha=p["alpha"], mu=p["mu"], tau_ms=p["tau_ms"], w_max_us=p["w_max_us"],
                        pairing=p["pairing"], **common)
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return Plasticity(rules={"input_to_E": made})


def _common():
    from pathlib import Path

    return Path(__file__).resolve().parent.parent / "common"
