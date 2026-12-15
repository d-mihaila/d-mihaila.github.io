"""Part 5 — the plasticity rules: every formula in one place.

Three rules act on the plastic projection X -> E (784 inputs -> 1024 E cells) of the trained PING
and COBA networks: van Rossum (+ ADS), Gütig and the triplet rule. This file states them, gives float64
NumPy versions for one synapse or many independent copies (the two-cell bench of the calibration
notebook), and builds them for the networks (snnlab), where the validated implementations in common/ do
the work: common/network_rules.py (van Rossum, Gütig, ADS) and common/triplet_rule.py (Pfister & Gerstner's triplet rule).
The calcium rule (Graupner & Brunel), part 5's third rule until 11 Dec 2026, is kept in the appendix at
the bottom of this file (and of rule_equations.tex); its 200-s runs are done and stay in the records.

THE UNIVERSAL COMPARISON (the matching, 11 Dec 2026; plasticity_matching.ipynb, rule_equations.pdf)
    Every rule: All-to-All interactions, Bi & Poo's window time constants (tau_plus = 16.8 ms, tau_minus = 33.7 ms),
    and at its target weight w_t the same per-pair window, Bi & Poo's (2001) per-pair change constrained so that
    potentiation and depression cancel under uncorrelated firing (parameters.BP_MATCH):
        Delta w / w_t = +p e^(-Dt / tau_plus)  (Dt > 0),   -d e^(Dt / tau_minus)  (Dt < 0),   p tau_plus = d tau_minus
    The triplet rule meets it as the mean window at its cell's goal rate (its lone-pair window is depression-dominated
    and the triplet term makes up the rest). The rules differ only in how the window changes with the weight (van Rossum,
    Gütig) and with the postsynaptic rate and spike pattern (triplet).

Conventions (as in the networks; dt = 0.1 ms)
    Delta t = t_post - t_pre, K(Delta t) = exp(-Delta t / tau_plus) for Delta t > 0, exp(Delta t / tau_minus) for
    Delta t < 0 (tau_plus = 16.8 ms, tau_minus = 33.7 ms for every rule since the matching (11 Dec 2026); 20 ms both before).
    A presynaptic spike is its arrival at the synapse (X -> E has no transmission delay).
    Spikes in the same step never pair. Potentiation and depression of one step both use the
    weight at the start of the step. Existing synapses only: a trained zero stays zero, and an
    existing weight never falls below 1e-6 w_max (it is never lost). Weights are clipped to
    [0, w_max].

Pairing: ALL-TO-ALL for every rule since the matching (11 Dec 2026) (PAIRING; plasticity_matching.ipynb, Figure M3). Each spike adds 1
    to its traces, so every pre-post pair counts and the window is exactly what each pair contributes. Van Rossum et al.
    (2000) note that for Poisson trains this changes only the rate of change, not the equilibrium; Gütig's paper sums
    all pairs; Pfister & Gerstner found a slight preference for All-to-All. Kept on the bench for comparison:
    "nearest" (Pfister & Gerstner's Nearest-Spike: each spike resets its trace to 1) and "restricted" (NEST's
    stdp_nn_restr_synapse, part 5's choice for van Rossum and Gütig until the matching of 11 Dec 2026: a post spike pairs only with the
    latest pre spike before it, and only if that pre spike came after the previous post spike, and likewise for a pre
    spike; each spike takes part in at most one potentiation and one depression).

1. van Rossum, Bi & Turrigiano (2000)
    pre before post:   dw = K(Dt) [ c_p      + nu w ]
    post before pre:   dw = K(Dt) [ -c_d w   + nu w ],   nu ~ N(0, sigma^2), a fresh draw per update
    Potentiation is additive, depression multiplicative: under uncorrelated firing (All-to-All) the weight
    settles where c_p tau_plus = c_d w tau_minus, i.e. at w_target = c_p tau_plus / (c_d tau_minus) (= c_p / c_d
    for one time constant, the paper's). Part 5 runs it without noise.
    In the shared form below: a_plus = c_p, mu_plus = 0; a_minus = c_d w_max, mu_minus = 1.

    + activity-dependent scaling (ADS, his Eq. 3), one sensor per E cell (x10 the paper's speed):
        tau_a da/dt = -a + sum_spikes delta(t - t_k)     (a in Hz: jumps by 1000/tau_a per spike)
        dw/dt = beta w (a_goal - a) + gamma w int_0^t (a_goal - a) dt'
    Every input of a cell is multiplied by the same factor. In the networks the factor is applied
    in steps of 1e-4 in log (float32-safe, network_rules._homeostasis).

2. Gütig, Aharonov, Rotter & Sompolinsky (2003)
    w_hat = w / w_max
    pre before post:   dw =  lambda w_max (1 - w_hat)^mu        K(Dt)
    post before pre:   dw = -lambda w_max alpha w_hat^mu        K(Dt)
    No noise. Under uncorrelated firing (All-to-All) the weight settles at w_hat* = 1 / (1 + alpha_eff^(1/mu)), with
    alpha_eff = alpha tau_minus / tau_plus the ratio of the depression and potentiation AREAS (= alpha for one time
    constant, the paper's; part 5 keeps the paper's alpha_eff = 1.05).
    In the shared form: a_plus = lambda w_max, a_minus = alpha lambda w_max, mu_plus = mu_minus = mu.

Shared STDP form (snnlab's NonlinearSTDP + van Rossum's noise; network_rules.py):
    pre before post:   dw = e^(-Dt / tau_plus) [ a_plus  (1 - w_hat)^mu_plus  + nu w ]
    post before pre:   dw = e^(Dt / tau_minus) [ -a_minus w_hat^mu_minus       + nu w ]

3. Triplet STDP: Pfister & Gerstner (2006), the full model (their Eqs. 1-4)
    traces of the pre spikes: r1 (tau_plus = 16.8 ms), r2 (tau_x); of the post spikes: o1 (tau_minus = 33.7 ms), o2 (tau_y)
    pre spike at t:    dw = -o1(t) [ A2- s + A3- r2(t - eps) ]
    post spike at t:   dw = +r1(t) [ A2+ s + A3+ o2(t - eps) ]
        (eps: r2 and o2 are read before the spike's own jump: the triplet is pre-post-pre or post-pre-post)
    All-to-All (pairing "all_to_all"): each spike adds 1 to its traces. Nearest-Spike ("nearest"): each spike sets its
        traces to 1, so only the latest spike is remembered (Pfister & Gerstner's Fig. 1C; not the "restricted" pairing
        of van Rossum and Gütig above). Each interaction has its own fit (parameters.PG_TABLES): visual cortex minimal,
        All-to-All: A2+ = 0, A3+ = 6.5e-3, A2- = 7.1e-3, A3- = 0, tau_y = 114 ms; Nearest-Spike: A3+ = 5e-2, A2- = 8e-3,
        tau_y = 40 ms. The calibration notebook reproduces their fitting errors with this code (Figure 10).
    Sliding threshold (their BCM section: A2+- -> A2+- <nu^p> / rho0^p), per E cell, rho0 = the cell's goal:
        s_j(t) = (nu_bar_j(t) / nu_goal_j)^p,   tau_r_j dnu_bar/dt = -nu_bar + sum_spikes delta(t - t_k) (Hz),
        nu_bar starts at the goal (as ADS's sensor). p = 0 switches it off (s = 1). tau_r_j may differ per cell
        (parameters.triplet_tau_r: fast enough that the rate loop is stable, plasticity_matching.ipynb Figure M7).
    Additive: the change does not depend on w (no fixed point in w; the BCM threshold is a post RATE). Under independent
    Poisson pre (rate rho) and post (rate nu) firing the mean drift is (triplet_rate_terms)
        A2+ s nu E[r1] + A3+ nu E[r1] E[o2] - A2- s rho E[o1] - A3- rho E[o1] E[r2]
        All-to-All: E[r1] = rho tau_plus, E[o2] = nu tau_y, E[o1] = nu tau_minus, E[r2] = rho tau_x
                    -> minimal: rho nu [A3+ tau_plus tau_y nu - A2- s tau_minus], zero at nu = A2- s tau_minus / (A3+ tau_plus tau_y)
        Nearest-Spike: E[r1] = rho tau_plus / (1 + rho tau_plus), E[o2] = nu tau_y / (1 + nu tau_y), ... (saturating)
    zero at the cell's goal rate when A3+_j is set by triplet_balance (parameters.triplet).

Appendix. Graupner & Brunel (2012), calcium (part 5 ran two fitted sets: parameters.py, appendix)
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
TAU_PLUS_MS, TAU_MINUS_MS = 16.8, 33.7  # Bi & Poo (2001), Fig. 1: every rule since the matching (11 Dec 2026)
PAIRING = "all_to_all"  # every rule since the matching (11 Dec 2026) ("restricted" for van Rossum and Gütig before)
STDP_PAIRINGS = ("all_to_all", "nearest", "restricted")  # the bench; the networks: all_to_all or restricted
FLOOR_FRACTION = 1e-6


def _stdp_taus(p):
    """(tau_plus, tau_minus) of a parameter dict: tau_plus_ms and tau_minus_ms, or tau_ms for both (before the matching)."""
    if "tau_plus_ms" in p:
        return float(p["tau_plus_ms"]), float(p["tau_minus_ms"])
    return float(p["tau_ms"]), float(p["tau_ms"])


# ---------------------------------------------------------------------------
# STDP: the shared form, and each rule in it
# ---------------------------------------------------------------------------


def vanrossum_stdp(p):
    """Shared STDP form of van Rossum's rule from its parameters
    (c_p_us, c_d, tau_plus_ms, tau_minus_ms (or tau_ms), w_max_us, sigma; parameters.vanrossum)."""
    tp, tm = _stdp_taus(p)
    return dict(rule="stdp", a_plus=p["c_p_us"], a_minus=p["c_d"] * p["w_max_us"], mu_plus=0.0, mu_minus=1.0,
                tau_plus_ms=tp, tau_minus_ms=tm, w_max=p["w_max_us"], sigma=p.get("sigma", 0.0),
                pairing=p.get("pairing", PAIRING))


def gutig_stdp(p, lam_factor=1.0):
    """Shared STDP form of Gütig's rule (lam, alpha, mu, tau_plus_ms, tau_minus_ms (or tau_ms), w_max_us;
    parameters.gutig)."""
    lam = p["lam"] * lam_factor
    tp, tm = _stdp_taus(p)
    return dict(rule="stdp", a_plus=lam * p["w_max_us"], a_minus=p["alpha"] * lam * p["w_max_us"],
                mu_plus=p["mu"], mu_minus=p["mu"], tau_plus_ms=tp, tau_minus_ms=tm, w_max=p["w_max_us"], sigma=0.0,
                pairing=p.get("pairing", PAIRING))


def stdp_amplitudes(cfg, w):
    """(potentiation, depression) amplitude of one pair at Dt -> 0 for weight w (uS; both >= 0)."""
    w_hat = np.clip(np.asarray(w, dtype=float) / cfg["w_max"], 0, 1)
    up = cfg["a_plus"] * ((1 - w_hat) ** cfg["mu_plus"] if cfg["mu_plus"] else 1.0)
    down = cfg["a_minus"] * w_hat ** cfg["mu_minus"]
    return up, down


def stdp_pair_change(cfg, w, dt_ms):
    """Deterministic change (uS) of one isolated pair at weight w; dt = t_post - t_pre.

    One pair with nothing before it, so the pairing scheme does not matter; dt = 0 gives 0."""
    dt_ms = np.asarray(dt_ms, dtype=float)
    up, down = stdp_amplitudes(cfg, w)
    k_up = np.exp(-np.abs(dt_ms) / cfg["tau_plus_ms"])
    k_down = np.exp(-np.abs(dt_ms) / cfg["tau_minus_ms"])
    return np.where(dt_ms > 0, k_up * up, np.where(dt_ms < 0, -k_down * down, 0.0))


def stdp_fixed_point(cfg):
    """The weight (uS) at which potentiation and depression cancel under uncorrelated Poisson firing with All-to-All
    pairing: the window's two areas are equal, a_plus f+(w) tau_plus = a_minus f-(w) tau_minus (independent of both
    rates). With one time constant (tau_plus = tau_minus) it is also where one pre-post and one post-pre pair at the
    same |Dt| cancel."""
    tp, tm = cfg["tau_plus_ms"], cfg["tau_minus_ms"]
    if cfg["mu_plus"] == 0 and cfg["mu_minus"] == 1:  # van Rossum: c_p tau_plus = c_d w tau_minus
        return cfg["a_plus"] * tp / (cfg["a_minus"] * tm) * cfg["w_max"]
    alpha_eff = cfg["a_minus"] * tm / (cfg["a_plus"] * tp)
    return cfg["w_max"] / (1 + alpha_eff ** (1 / cfg["mu_minus"]))


def stdp_poisson_drift(cfg, w, pre_hz, post_hz):
    """Mean drift dw/dt (uS/s) of one synapse at weight w under independent Poisson pre (rate rho) and post (rate nu)
    firing, for the cfg's pairing (no noise):
        All-to-All:   rho nu [ A+(w) tau_plus - A-(w) tau_minus ]
        Nearest-Spike (traces reset to 1): nu A+(w) rho tau_plus / (1 + rho tau_plus) - rho A-(w) nu tau_minus / (1 + nu tau_minus)
        restricted: as Nearest-Spike, but a pair counts only if no spike of the other cell came between, i.e. the
            latest pre before a post spike must also be later than the previous post spike:
            nu A+(w) rho / (rho + nu + 1/tau_plus) - rho A-(w) nu / (rho + nu + 1/tau_minus)
    Rates in Hz, taus in ms."""
    up, down = stdp_amplitudes(cfg, w)
    rho, nu = np.asarray(pre_hz, float) / 1000.0, np.asarray(post_hz, float) / 1000.0  # per ms
    tp, tm = cfg["tau_plus_ms"], cfg["tau_minus_ms"]
    if cfg["pairing"] == "all_to_all":
        e_up, e_down = rho * tp, nu * tm
    elif cfg["pairing"] == "nearest":
        e_up, e_down = rho * tp / (1 + rho * tp), nu * tm / (1 + nu * tm)
    elif cfg["pairing"] == "restricted":
        e_up, e_down = rho / (rho + nu + 1 / tp), nu / (rho + nu + 1 / tm)
    else:
        raise ValueError(f"unknown pairing {cfg['pairing']!r}")
    return 1000.0 * (nu * up * e_up - rho * down * e_down)  # per ms -> per s


def run_stdp(cfg, pre, post, w0, *, rng=None):
    """Either STDP rule on n independent synapses (one pre and one post train per column).

    pre, post: bool [steps, n]; w0: scalar or [n] (uS). Event driven (only steps with a spike are
    visited); all_to_all, nearest (traces reset to 1) or restricted pairing as cfg['pairing']. Returns dict(w,
    up, down, noise) with the summed deterministic potentiation (>= 0), depression (<= 0) and noise.
    Same conventions as common/network_rules.py (4_rule_comparison/speed_match.py checks them)."""
    steps, n = pre.shape
    w = np.broadcast_to(np.asarray(w0, float), (n,)).copy()
    present = w > 0
    tau_p, tau_m, w_max = cfg["tau_plus_ms"], cfg["tau_minus_ms"], cfg["w_max"]
    a_plus, a_minus, mu_p, mu_m, sigma = cfg["a_plus"], cfg["a_minus"], cfg["mu_plus"], cfg["mu_minus"], cfg["sigma"]
    if cfg["pairing"] not in STDP_PAIRINGS:
        raise ValueError(f"pairing must be one of {STDP_PAIRINGS}")
    restricted = cfg["pairing"] == "restricted"
    reset = 0.0 if cfg["pairing"] == "nearest" else 1.0  # Nearest-Spike: a spike sets its trace to 1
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
                amp = np.where(ok, np.exp(-lag * DT_MS / tau_p), 0.0)
            else:
                amp = pre_trace[q] * np.exp(-(t - pre_seen[q]) * DT_MS / tau_p)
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
                amp = np.where(ok, np.exp(-age * DT_MS / tau_m), 0.0)
            else:
                amp = post_trace[r] * np.exp(-(t - post_seen[r]) * DT_MS / tau_m)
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
            pre_trace[r] = reset * pre_trace[r] * np.exp(-(t - pre_seen[r]) * DT_MS / tau_p) + 1.0
            pre_seen[r] = t
            last_pre[r] = t
        if q.size:
            post_trace[q] = reset * post_trace[q] * np.exp(-(t - post_seen[q]) * DT_MS / tau_m) + 1.0
            post_seen[q] = t
            last_post[q] = t
    return dict(w=w, up=up, down=down, noise=noise)



# ---------------------------------------------------------------------------
# Triplet STDP: Pfister & Gerstner (2006), the full model (minimal: A2+ = 0 and/or A3- = 0)
# ---------------------------------------------------------------------------

PG_PAIRINGS = ("all_to_all", "nearest")


def triplet_stdp(p):
    """The bench form of Pfister & Gerstner's triplet rule from its parameters (parameters.triplet or a paper set).

    Amplitudes in the weight's unit (uS in part 5; relative units for the paper's own sets). a3_plus and goal_hz may
    be one value or one per column (each column of the bench is its own cell). Missing A2+, A3-, tau_x: 0, 0, 100 ms."""
    pairing = p.get("pairing", "all_to_all")
    if pairing not in PG_PAIRINGS:
        raise ValueError(f"pairing must be one of {PG_PAIRINGS} (Pfister & Gerstner's All-to-All or Nearest-Spike)")
    return dict(rule="triplet", a2_plus=float(p.get("a2_plus_us", p.get("a2_plus", 0.0))),
                a3_plus=np.asarray(p.get("a3_plus_us", p.get("a3_plus")), float),
                a2_minus=float(p.get("a2_minus_us", p.get("a2_minus"))),
                a3_minus=float(p.get("a3_minus_us", p.get("a3_minus", 0.0))),
                tau_plus=float(p["tau_plus_ms"]), tau_minus=float(p["tau_minus_ms"]),
                tau_x=float(p.get("tau_x_ms") or 100.0), tau_y=float(p["tau_y_ms"]),
                w_max=float(p.get("w_max_us", 100.0)), pairing=pairing, slide_p=float(p.get("slide_p", 0.0)),
                tau_r_ms=np.asarray(p.get("tau_r_ms", 5000.0), float), goal_hz=np.asarray(p.get("goals_hz", 1.0), float))


def triplet_slide(cfg, sensor_hz):
    """The sliding threshold's factor on A2+ and A2-: (sensor / goal)^p (1 if p = 0)."""
    if not cfg["slide_p"]:
        return np.ones(np.broadcast(np.asarray(sensor_hz), cfg["goal_hz"]).shape)
    return (np.asarray(sensor_hz, float) / cfg["goal_hz"]) ** cfg["slide_p"]


def _a3(cfg, a3_plus):
    a3 = cfg["a3_plus"] if a3_plus is None else a3_plus
    if np.ndim(a3) != 0:
        raise ValueError("give one A3+ (a3_plus=...): this cfg has one per cell")
    return float(a3)


def triplet_pair_change(cfg, dt_ms, *, slide=1.0):
    """Change of one lone pair (pre at 0, post at dt), nothing before it: +A2+ e^(-dt/tau_plus) for dt > 0,
    -A2- e^(dt/tau_minus) for dt < 0. The triplet terms need a second spike, so a lone pair has none of them."""
    dt_ms = np.asarray(dt_ms, float)
    up = cfg["a2_plus"] * slide * np.exp(-dt_ms / cfg["tau_plus"])
    down = -cfg["a2_minus"] * slide * np.exp(dt_ms / cfg["tau_minus"])
    return np.where(dt_ms > 0, up, np.where(dt_ms < 0, down, 0.0))


def triplet_window(cfg, dt_ms, post_hz, *, a3_plus=None, slide=1.0):
    """The pair window as a cell that fires (Poisson) at post_hz sees it: the mean change from one pre spike paired
    with the cell's next post spike dt later (dt > 0), or with its latest post spike dt before (dt < 0), averaged over
    the cell's earlier spikes. The triplet factor o2 at the post spike: all_to_all E[o2] = nu tau_y (every earlier
    post spike); nearest: E[o2] = e^(-dt/tau_y) nu / (nu + 1/tau_y) (the post spike before the pre one). A3- is left
    out (0 in the minimal models)."""
    dt_ms = np.asarray(dt_ms, float)
    nu = float(post_hz) / 1000.0
    if cfg["pairing"] == "all_to_all":
        o2 = nu * cfg["tau_y"]
    else:
        o2 = np.exp(-np.maximum(dt_ms, 0.0) / cfg["tau_y"]) * nu / (nu + 1.0 / cfg["tau_y"])
    up = (cfg["a2_plus"] * slide + _a3(cfg, a3_plus) * o2) * np.exp(-dt_ms / cfg["tau_plus"])
    down = -cfg["a2_minus"] * slide * np.exp(dt_ms / cfg["tau_minus"])
    return np.where(dt_ms > 0, up, np.where(dt_ms < 0, down, 0.0))


def triplet_rate_terms(cfg, pre_hz, post_hz):
    """The mean drift per second, per unit of each amplitude, under independent Poisson pre (pre_hz) and post (post_hz)
    spikes, in continuous time: dict(U2, U3, D2, D3) with drift = A2+ s U2 + A3+ U3 - A2- s D2 - A3- D3.
    all_to_all: the traces sum every earlier spike (E[r1] = rho tau_plus, E[o2] = nu tau_y, ...);
    nearest: each trace holds only the latest spike (E[r1] = rho tau_plus / (1 + rho tau_plus), ...)."""
    rho = np.asarray(pre_hz, float) / 1000.0
    nu = np.asarray(post_hz, float) / 1000.0
    tp, tm, tx, ty = cfg["tau_plus"], cfg["tau_minus"], cfg["tau_x"], cfg["tau_y"]
    if cfg["pairing"] == "all_to_all":
        r1, r2, o1, o2 = rho * tp, rho * tx, nu * tm, nu * ty
    else:
        r1, r2, o1, o2 = rho * tp / (1 + rho * tp), rho * tx / (1 + rho * tx), nu * tm / (1 + nu * tm), nu * ty / (1 + nu * ty)
    return dict(U2=1000.0 * nu * r1, U3=1000.0 * nu * r1 * o2, D2=1000.0 * rho * o1, D3=1000.0 * rho * o1 * r2)


def triplet_drift(cfg, pre_hz, post_hz, *, sensor_hz=None, a3_plus=None, goal_hz=None):
    """Mean drift (per s, in the amplitudes' unit) under independent Poisson pre and post firing.

    sensor_hz: the sliding threshold's sensor (default: at the goal, factor 1, as at the start of a run;
    pass post_hz for the steady state, where the sensor has settled at the cell's rate). a3_plus, goal_hz: one
    cell's (when cfg has one per cell)."""
    t = triplet_rate_terms(cfg, pre_hz, post_hz)
    a3 = cfg["a3_plus"] if a3_plus is None else a3_plus
    if sensor_hz is None:
        s = 1.0
    else:
        s = triplet_slide(cfg if goal_hz is None else dict(cfg, goal_hz=np.asarray(goal_hz, float)), sensor_hz)
    return cfg["a2_plus"] * s * t["U2"] + a3 * t["U3"] - cfg["a2_minus"] * s * t["D2"] - cfg["a3_minus"] * t["D3"]


def triplet_balance(cfg, goal_hz, pre_hz):
    """A3+ for which the drift under independent Poisson firing is zero at post rate goal_hz (pre rate pre_hz), with
    the sliding threshold's sensor at the goal (factor 1) and cfg's other amplitudes. Scalar or one per goal."""
    t = triplet_rate_terms(cfg, pre_hz, goal_hz)
    return (cfg["a2_minus"] * t["D2"] + cfg["a3_minus"] * t["D3"] - cfg["a2_plus"] * t["U2"]) / t["U3"]


def triplet_threshold(cfg, pre_hz, *, a3_plus=None, hi_hz=2000.0):
    """The post rate at which the drift changes sign (the BCM threshold), sensor fixed (factor 1)."""
    f = lambda nu: triplet_drift(cfg, pre_hz, nu, a3_plus=a3_plus)  # noqa: E731
    lo, hi = 1e-6, hi_hz
    if f(hi) < 0:
        return np.inf
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return math.sqrt(lo * hi)


def run_triplet(cfg, pre, post, w0, *, sensor0_hz=None, record=False):
    """Pfister & Gerstner's triplet rule on n independent synapses (one pre and one post train per column; each
    column is its own cell, with its own sliding-threshold sensor, goal and A3+).

    pre, post: bool [steps, n]; w0: scalar or [n]. Event driven. Traces r1 (tau_plus), r2 (tau_x) of the pre spikes
    and o1 (tau_minus), o2 (tau_y) of the post spikes: all_to_all, each spike adds 1; nearest, each spike sets its
    traces to 1. At a pre spike  w -= o1 [A2- s + A3- r2]; at a post spike  w += r1 [A2+ s + A3+ o2]; every trace is
    read before the step's own spikes change it (the paper's epsilon; same-step pre and post do not pair). The
    sliding threshold s in step t uses the sensor decayed to t, before this step's post spikes are added
    (= common/triplet_rule.step). record=True also returns the traces just after every event (column 0).
    Returns dict(w, up, down, sensor_hz[, trace])."""
    steps, n = pre.shape
    w = np.broadcast_to(np.asarray(w0, float), (n,)).copy()
    present = w > 0
    tp, tm, tx, ty, w_max = cfg["tau_plus"], cfg["tau_minus"], cfg["tau_x"], cfg["tau_y"], cfg["w_max"]
    a2p, a2m, a3m = cfg["a2_plus"], cfg["a2_minus"], cfg["a3_minus"]
    a3 = np.broadcast_to(cfg["a3_plus"], (n,)).astype(float)
    goal = np.broadcast_to(cfg["goal_hz"], (n,)).astype(float)
    p_slide = cfg["slide_p"]
    tau_r = np.broadcast_to(cfg["tau_r_ms"], (n,)).astype(float)  # the sensor's time constant, one value or one per cell
    nearest = cfg["pairing"] == "nearest"
    floor = FLOOR_FRACTION * w_max
    r1, r2, r_seen = np.zeros(n), np.zeros(n), np.zeros(n, np.int64)
    o1, o2, o_seen = np.zeros(n), np.zeros(n), np.zeros(n, np.int64)
    sensor = goal.copy() if sensor0_hz is None else np.broadcast_to(np.asarray(sensor0_hz, float), (n,)).copy()
    sensor_seen = np.full(n, -1, np.int64)  # the sensor's value is that of the step before the first (as the network's)
    up, down = np.zeros(n), np.zeros(n)
    trace = [] if record else None
    for t in np.flatnonzero(pre.any(axis=1) | post.any(axis=1)):
        q = np.flatnonzero(post[t])  # cells that fire now
        r = np.flatnonzero(pre[t])  # inputs that arrive now
        w_start = w.copy()
        dr_ = np.exp(-(t - r_seen) * DT_MS / tp), np.exp(-(t - r_seen) * DT_MS / tx)
        do_ = np.exp(-(t - o_seen) * DT_MS / tm), np.exp(-(t - o_seen) * DT_MS / ty)
        r1_now, r2_now, o1_now, o2_now = r1 * dr_[0], r2 * dr_[1], o1 * do_[0], o2 * do_[1]
        if p_slide:
            s_all = (sensor * np.exp(-(t - sensor_seen) * DT_MS / tau_r) / goal) ** p_slide
        else:
            s_all = np.ones(n)
        d_q = r1_now[q] * (a2p * s_all[q] + a3[q] * o2_now[q]) if q.size else None
        d_r = -o1_now[r] * (a2m * s_all[r] + a3m * r2_now[r]) if r.size else None
        if q.size:
            up[q] += d_q
        if r.size:
            down[r] += d_r
        touched = np.union1d(q, r)
        delta = np.zeros(touched.size)
        if d_q is not None:
            delta[np.searchsorted(touched, q)] += d_q
        if d_r is not None:
            delta[np.searchsorted(touched, r)] += d_r
        wt = w_start[touched]
        delta = np.where(present[touched], np.maximum(delta, floor - wt), 0.0)
        w[touched] = np.clip(wt + delta, 0.0, w_max)
        if r.size:  # the pre traces: decay to now, then the spike
            r1[r], r2[r] = (1.0, 1.0) if nearest else (r1_now[r] + 1.0, r2_now[r] + 1.0)
            r_seen[r] = t
        if q.size:
            o1[q], o2[q] = (1.0, 1.0) if nearest else (o1_now[q] + 1.0, o2_now[q] + 1.0)
            o_seen[q] = t
            sensor[q] = sensor[q] * np.exp(-(t - sensor_seen[q]) * DT_MS / tau_r[q]) + 1000.0 / tau_r[q]
            sensor_seen[q] = t
        if record:
            trace.append((t, r1[0] if r.size and r[0] == 0 else r1_now[0], r2[0] if r.size and r[0] == 0 else r2_now[0],
                          o1[0] if q.size and q[0] == 0 else o1_now[0], o2[0] if q.size and q[0] == 0 else o2_now[0], w[0]))
    sensor_end = sensor * np.exp(-(steps - 1 - sensor_seen) * DT_MS / tau_r)
    out = dict(w=w, up=up, down=down, sensor_hz=sensor_end)
    if record:
        out["trace"] = np.array(trace)
    return out


def triplet_traces(cfg, pre_ms, post_ms, t_end_ms, dt_ms=0.5):
    """The four traces r1, r2, o1, o2 of one synapse over time (for drawing Pfister & Gerstner's Figure 1B, C):
    times (ms) and a dict of arrays; each trace jumps (all_to_all: +1; nearest: to 1) at its spikes."""
    t = np.arange(0.0, t_end_ms + dt_ms / 2, dt_ms)
    out = {}
    for name, spikes, tau in (("r1", pre_ms, cfg["tau_plus"]), ("r2", pre_ms, cfg["tau_x"]),
                              ("o1", post_ms, cfg["tau_minus"]), ("o2", post_ms, cfg["tau_y"])):
        x = np.zeros_like(t)
        for s in sorted(spikes):
            after = t >= s
            if cfg["pairing"] == "nearest":
                x = np.where(after, np.exp(-(t - s) / tau), x)
            else:
                x = x + np.where(after, np.exp(-(t - s) / tau), 0.0)
        out[name] = x
    return t, out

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


def paired_trains(dt_ms, freq_hz, n_pairs, *, t0_ms=50.0, tail_ms=400.0):
    """Sjöström's pairing protocol: n_pairs pre-post pairs at lag dt_ms, repeated at freq_hz; one column per
    (dt, freq) combination of the two broadcast arrays. Returns (pre, post, dts, freqs) with dts, freqs flat."""
    dts, freqs = (np.ravel(x) for x in np.broadcast_arrays(np.asarray(dt_ms, float), np.asarray(freq_hz, float)))
    period = np.rint(1000.0 / freqs / DT_MS).astype(int)
    t0 = steps_of(t0_ms) + np.maximum(0, -np.rint(dts / DT_MS).astype(int))
    steps = int((t0 + (n_pairs - 1) * period).max() + steps_of(max(0.0, dts.max())) + steps_of(tail_ms))
    pre = np.zeros((steps, dts.size), bool)
    post = np.zeros((steps, dts.size), bool)
    for c in range(dts.size):
        start = t0[c] + period[c] * np.arange(n_pairs)
        pre[start, c] = True
        post[start + int(round(dts[c] / DT_MS)), c] = True
    return pre, post, dts, freqs


def pattern_trains(patterns, n_rep, freq_hz, *, t0_ms=50.0, tail_ms=400.0):
    """One column per pattern: a pattern (pre spike times, post spike times; ms, relative to its start) repeated n_rep
    times at freq_hz (one value, or one per pattern). Returns (pre, post) bool [steps, n_patterns]."""
    freqs = np.broadcast_to(np.asarray(freq_hz, float), (len(patterns),))
    period = np.rint(1000.0 / freqs / DT_MS).astype(int)
    lo = [min([*pre_, *post_]) for pre_, post_ in patterns]
    hi = [max([*pre_, *post_]) for pre_, post_ in patterns]
    t0 = steps_of(t0_ms)
    steps = int(max(t0 + (n_rep - 1) * p_ + steps_of(h - l) for p_, l, h in zip(period, lo, hi)) + steps_of(tail_ms))
    pre = np.zeros((steps, len(patterns)), bool)
    post = np.zeros((steps, len(patterns)), bool)
    for c, (pre_, post_) in enumerate(patterns):
        start = t0 + period[c] * np.arange(n_rep)
        for times, arr in ((pre_, pre), (post_, post)):
            for x in times:
                arr[start + int(round((x - lo[c]) / DT_MS)), c] = True
    return pre, post


def poisson_trains(rate_hz, steps, n, rng):
    """Bernoulli trains with probability rate dt per step (snnlab's encoder); rate scalar or per column."""
    prob = np.broadcast_to(np.asarray(rate_hz, float) * DT_MS / 1000.0, (n,))
    return rng.random((steps, n)) < prob[None, :]


def poisson_times(rate_hz, seconds, n, rng):
    """n independent Poisson trains as sorted spike times (ms) in [0, seconds)."""
    return [np.sort(rng.uniform(0, seconds * 1000.0, rng.poisson(rate_hz * seconds))) for _ in range(n)]


# ---------------------------------------------------------------------------
# The networks (snnlab): the validated implementations in common/
# ---------------------------------------------------------------------------


def network_plasticity(params, *, goals_hz=None, seed=0, dt_ms=DT_MS):
    """snnlab Plasticity on input_to_E for one variant's parameters (parameters.variant_params).

    params["rule"]: "vanrossum", "gutig", "triplet" or "calcium" (appendix); params["homeostasis"]: "none" or
    "cell" (van Rossum + ADS; needs goals_hz, one goal per E cell). The triplet rule carries its own goals
    (its sliding threshold, params["triplet"]["goals_hz"]). Needs snnlab and torch."""
    if str(_common()) not in sys.path:
        sys.path.insert(0, str(_common()))
    from snnlab.plasticity import Plasticity

    rule = params["rule"]
    if rule == "calcium":
        import calcium_rule

        ca = params["calcium"]
        made = calcium_rule.rule(ca["params"], dt_ms=dt_ms, w_max_us=ca["w_max_us"], rho0=ca["rho0"])
        return Plasticity(rules={"input_to_E": made})
    if rule == "triplet":
        import triplet_rule

        p = params["triplet"]
        made = triplet_rule.rule(a2_plus_us=p["a2_plus_us"], a3_plus_us=p["a3_plus_us"], a2_minus_us=p["a2_minus_us"],
                                 a3_minus_us=p["a3_minus_us"], tau_plus_ms=p["tau_plus_ms"], tau_minus_ms=p["tau_minus_ms"],
                                 tau_x_ms=p["tau_x_ms"], tau_y_ms=p["tau_y_ms"], w_max_us=p["w_max_us"], pairing=p["pairing"],
                                 slide_p=p["slide_p"], tau_r_ms=p["tau_r_ms"], goals_hz=p["goals_hz"],
                                 existing_only=params["existing_only"], floor_fraction=FLOOR_FRACTION)
        return Plasticity(rules={"input_to_E": made})
    import network_rules as nr

    common = dict(existing_only=params["existing_only"], seed=seed, floor_fraction=FLOOR_FRACTION)
    if params.get("homeostasis", "none") != "none":
        if params["homeostasis"] != "cell" or goals_hz is None:
            raise ValueError("ADS runs per cell and needs every cell's goal (goals_hz)")
        common.update(params["scaling"], homeostasis="cell", goals_hz=[float(g) for g in goals_hz])
    if rule == "vanrossum":
        p = params["vanrossum"]
        tp, tm = _stdp_taus(p)
        made = nr.vanrossum(c_p_us=p["c_p_us"], c_d=p["c_d"], tau_plus_ms=tp, tau_minus_ms=tm, w_max_us=p["w_max_us"],
                            sigma=p["sigma"], pairing=p["pairing"], **common)
    elif rule == "gutig":
        p = params["gutig"]
        tp, tm = _stdp_taus(p)
        made = nr.gutig(lam=p["lam"], alpha=p["alpha"], mu=p["mu"], tau_plus_ms=tp, tau_minus_ms=tm,
                        w_max_us=p["w_max_us"], pairing=p["pairing"], **common)
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return Plasticity(rules={"input_to_E": made})


def _common():
    from pathlib import Path

    return Path(__file__).resolve().parent.parent / "common"


# ===========================================================================
# Appendix — calcium (Graupner & Brunel 2012): part 5's third rule until 11 Dec 2026
# ===========================================================================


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
