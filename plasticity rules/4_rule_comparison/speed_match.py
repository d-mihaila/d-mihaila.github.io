"""A two-cell test bench for the plasticity rules of the trained networks.

Section 4's networks use three rules (van Rossum STDP, Gütig STDP, Graupner &
Brunel calcium) with the parameters saved in
``data/4_rule_comparison/final/ten_digits.json``. This module drives one synapse
(one input, one E cell), or many independent copies of it, with spike trains
that we choose, and returns the weight change. Every copy is its own pair of
cells, so the copies are trials or conditions, never a network: nothing feeds
back from the weight to the spikes.

The equations and the discrete-time conventions are those of the code that ran
in the networks: ``common/network_rules.py`` (both STDP rules) and
``common/calcium_rule.py`` (calcium). ``check_against_network_code`` runs those
files on the same spikes and returns the largest difference; the notebook calls
it first. Conventions, as there:

- dt = 0.1 ms. A presynaptic spike is its arrival at the synapse (X -> E has no
  transmission delay in the networks).
- Spikes in the same step never pair.
- Potentiation and depression of one step both use the weight at the start of
  that step.
- van Rossum: restricted nearest-spike pairing. A post spike pairs with the
  latest earlier pre spike if that pre spike is not older than the previous post
  spike; a pre spike pairs with the latest earlier post spike likewise. Noise
  nu w with nu ~ N(0, sigma^2), a fresh draw for every update.
- Gütig: all-to-all pairing through traces (every earlier pre spike pairs with
  a post spike, weighted by exp(-lag / tau); likewise for depression).
- Existing synapses only: a weight never falls below 1e-6 w_max. Weights are
  then clipped to [0, w_max] (snnlab).
- van Rossum's ADS (cell homeostasis, network_rules._homeostasis): every column is
  its own cell. Its rate sensor a starts at the goal, decays with tau_a and jumps
  by 1000/tau_a Hz at each post spike; the integral sums dt (goal - a); every
  step multiplies the weight by exp(dt (beta (goal - a) + gamma integral)). The
  network applies that factor in steps of 1e-4 (in log), the bench continuously
  (closed forms between spikes), so the two differ by < 1e-4 of the weight. The
  bench is open loop: the post spikes do not answer to the weights, so ADS here
  only sees how the given trains' rate deviates from the goal.
- Calcium: c jumps by C_pre at a pre spike after the delay D (46 steps) and by
  C_post at a post spike, and decays with tau_Ca; rho follows the paper's Eq. 1
  without noise; w = w0 (1 + (b - 1) rho), w0 = trained weight / (1 + (b - 1) rho0).

Everything is float64 NumPy. Nothing here imports snnlab or torch, except two
optional helpers: ``check_against_network_code`` (torch) and
``replay_input_spikes`` (common/trained_networks.py, i.e. snnlab, the exp022 bank
and MNIST), which regenerates the input spikes the networks saw.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

DT_MS = 0.1
HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent  # "plasticity rules"
COMMON = FOLDER / "common"
DATA = FOLDER / "data" / "4_rule_comparison"
PARAMETERS = DATA / "final" / "ten_digits.json"
FROZEN = DATA / "4_long" / "cache" / "ten_digits"
WEIGHTS = DATA / "4_long" / "weights" / "ten_digits"
NETS = ("ping", "coba")

# The bench's rule variants (names used throughout the notebook).
VARIANTS = {
    "vr": "van Rossum STDP (as run: restricted, noise)",
    "vr_no_noise": "van Rossum STDP without noise",
    "vr_ads": "van Rossum STDP + ADS x100 (noise); needs goal=",
    "vr_ads_no_noise": "van Rossum STDP + ADS x100 without noise; needs goal=",
    "gutig": "Gütig, lambda as run (x1, all-to-all)",
    "gutig_x2p5": "Gütig, lambda x 2.5",
    "gutig_x5": "Gütig, lambda x 5",
    "gutig_restricted": "Gütig (x1) with restricted pairing",
    "calcium": "calcium (as run)",
}
# the networks' cache condition behind each final variant (part 4's cache holds their 0-50 s)
CONDITION = {"frozen": "frozen", "vr": "vr", "vr_no_noise": "vr_no_noise", "vr_ads": "vr_cell",
             "vr_ads_no_noise": "vr_cell_no_noise", "gutig": "gutig", "gutig_x2p5": "gutig_x2p5",
             "gutig_x5": "gutig_x5", "calcium": "calcium"}


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


def load_parameters(path=PARAMETERS):
    """{"ping": {...}, "coba": {...}}: the rule parameters the networks ran with."""
    meta = json.loads(Path(path).read_text())
    return {net: meta["networks"][net]["parameters"] for net in NETS}


def vr_config(p, *, sigma=None, k=None):
    """Van Rossum as the networks ran it (k_STDP = 10).

    k: another speed-up instead of 10 (c_p, c_d x k, sigma x sqrt(k)), e.g. k = 1
    for the paper's speed. sigma: replaces the (scaled) noise, e.g. 0."""
    v = p["vanrossum"]
    scale = 1.0 if k is None else k / p["settings"]["k_stdp"]
    s = v["sigma"] * math.sqrt(scale) if sigma is None else sigma
    return dict(rule="stdp", a_plus=v["c_p_us"] * scale, a_minus=v["c_d"] * scale * v["w_max_us"],
                mu_plus=0.0, mu_minus=1.0, tau_ms=v["tau_ms"], w_max=v["w_max_us"], sigma=s,
                pairing=v["pairing"])


def gutig_config(p, *, lam=None, lam_factor=1.0, mu=None, alpha=None, pairing=None):
    """Gütig as the networks ran it. lam (or lam_factor x the network's lambda), mu,
    alpha and pairing replace the network's values."""
    g = p["gutig"]
    lam = (g["lam"] if lam is None else lam) * lam_factor
    mu = g["mu"] if mu is None else mu
    alpha = g["alpha"] if alpha is None else alpha
    return dict(rule="stdp", a_plus=lam * g["w_max_us"], a_minus=alpha * lam * g["w_max_us"], mu_plus=mu,
                mu_minus=mu, tau_ms=g["tau_ms"], w_max=g["w_max_us"], sigma=0.0,
                pairing=pairing or g["pairing"], lam=lam)


def calcium_config(p, *, speed=1.0, c_post_factor=1.0):
    """Calcium as the networks ran it. speed > 1 divides tau (the efficacy's time
    constant), which speeds up every change of rho by that factor."""
    c = p["calcium"]
    q = dict(c["params"])
    q["tau_weight"] = q["tau_weight"] / speed
    q["c_post"] = q["c_post"] * c_post_factor
    q["delay_steps"] = int(round(q["delay_ms"] / DT_MS))
    q["rho0"] = c["rho0"]
    q["w_max"] = c["w_max_us"]
    q["rule"] = "calcium"
    return q


def ads_config(p, goal, *, slow=False):
    """van Rossum's cell ADS as the networks ran it (x100; slow=True: part 4b's x10).
    goal: each column's goal rate (Hz; a scalar or one per column)."""
    s = p["scaling_slow_ads"] if slow else p["scaling"]
    return dict(goal=goal, tau_rate_ms=float(s["tau_rate_ms"]), beta=float(s["beta"]), gamma=float(s["gamma"]))


def config(variant, p, **kw):
    """The bench's named variants (VARIANTS). The ADS variants need goal= (Hz)."""
    if variant == "vr":
        return vr_config(p, **kw)
    if variant == "vr_no_noise":
        return vr_config(p, sigma=0.0, **kw)
    if variant in ("vr_ads", "vr_ads_no_noise"):
        goal = kw.pop("goal")
        cfg = vr_config(p, **kw) if variant == "vr_ads" else vr_config(p, sigma=0.0, **kw)
        cfg["ads"] = ads_config(p, goal)
        return cfg
    if variant == "gutig":
        return gutig_config(p, **kw)
    if variant == "gutig_x2p5":
        return gutig_config(p, lam_factor=2.5, **kw)
    if variant == "gutig_x5":
        return gutig_config(p, lam_factor=5.0, **kw)
    if variant == "gutig_restricted":
        return gutig_config(p, pairing="restricted", **kw)
    if variant == "calcium":
        return calcium_config(p, **kw)
    raise ValueError(variant)


# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------


def pair_change(cfg, w, dt_ms):
    """Deterministic change of one isolated pair (dt = t_post - t_pre), STDP rules.

    One pair and nothing before it, so the pairing scheme does not matter.
    dt = 0 gives 0 (same-step pairs do not pair)."""
    w = np.asarray(w, dtype=float)
    dt_ms = np.asarray(dt_ms, dtype=float)
    k = np.exp(-np.abs(dt_ms) / cfg["tau_ms"])
    w_hat = np.clip(w / cfg["w_max"], 0, 1)
    up = cfg["a_plus"] * (1 - w_hat) ** cfg["mu_plus"]
    down = cfg["a_minus"] * w_hat ** cfg["mu_minus"]
    return np.where(dt_ms > 0, k * up, np.where(dt_ms < 0, -k * down, 0.0))


def restoring_slope(cfg, w):
    """d(down - up)/dw per pair (dimensionless): how much more a balanced pair of
    events (one up, one down, same kernel) takes away for every extra uS of weight.
    Linear relaxation to the fixed point at rate slope x (pairs per second)."""
    w_max = cfg["w_max"]
    w_hat = w / w_max
    d_up = -cfg["a_plus"] * cfg["mu_plus"] * (1 - w_hat) ** (cfg["mu_plus"] - 1) / w_max if cfg["mu_plus"] else 0.0
    d_down = cfg["a_minus"] * cfg["mu_minus"] * w_hat ** (cfg["mu_minus"] - 1) / w_max
    return float(d_down - d_up)


def calcium_mean_field(cfg, time_above_p, time_above_d):
    """Graupner & Brunel's mean field without noise: from the fractions of time the
    calcium spends above theta_p and theta_d, the efficacy's target rho_bar and its
    time constant tau_eff (s). Returns (rho_bar, tau_eff_s)."""
    g_p = cfg["gamma_p"] * time_above_p
    g_d = cfg["gamma_d"] * time_above_d
    total = g_p + g_d
    if total <= 0:
        return float("nan"), float("inf")
    return float(g_p / total), float(cfg["tau_weight"] / total / 1000.0)


# ---------------------------------------------------------------------------
# Spike trains: bool [steps, n], one column per independent synapse
# ---------------------------------------------------------------------------


def steps_of(ms):
    return int(round(ms / DT_MS))


def pairing_protocol(n_pairs, freq_hz, dt_ms, *, lead_ms=20.0, tail_ms=400.0):
    """Pre and post trains [steps, 1]: n_pairs pairs at freq_hz, post - pre = dt_ms."""
    period = steps_of(1000.0 / freq_hz)
    shift = steps_of(dt_ms)
    first = steps_of(lead_ms) + max(0, -shift)
    steps = first + (n_pairs - 1) * period + max(0, shift) + steps_of(tail_ms)
    pre = np.zeros((steps, 1), bool)
    post = np.zeros((steps, 1), bool)
    idx = first + period * np.arange(n_pairs)
    pre[idx, 0] = True
    post[idx + shift, 0] = True
    return pre, post


def pair_columns(dts_ms, *, t0_ms=150.0, tail_ms=600.0):
    """One isolated pair per column: pre at t0, post at t0 + dt (dt = post - pre).
    Returns pre, post: bool [steps, len(dts_ms)]."""
    dts = np.asarray(dts_ms, float)
    t0 = steps_of(t0_ms)
    steps = t0 + steps_of(max(0.0, dts.max())) + steps_of(tail_ms)
    pre = np.zeros((steps, dts.size), bool)
    post = np.zeros((steps, dts.size), bool)
    cols = np.arange(dts.size)
    pre[t0, cols] = True
    post[t0 + np.rint(dts / DT_MS).astype(int), cols] = True
    return pre, post


def poisson(rate_hz, steps, n, rng):
    """Bernoulli trains, probability rate * dt per step (snnlab's encoder).
    rate: a scalar or one rate per column."""
    p = np.broadcast_to(np.asarray(rate_hz, float) * DT_MS / 1000.0, (n,))
    return rng.random((steps, n)) < p[None, :]


def causal_post(pre, *, p_follow, lag_ms, jitter_ms, background, rng):
    """Post trains: background (bool array) plus, after each pre spike, one spike
    with probability p_follow at lag_ms (+- jitter_ms, Gaussian, at least one step).
    A minimal 'the input helps fire the cell'."""
    post = background.copy()
    t, j = np.nonzero(pre)
    keep = rng.random(t.size) < p_follow
    lag = np.maximum(1, np.rint((lag_ms + jitter_ms * rng.standard_normal(keep.sum())) / DT_MS)).astype(int)
    tt = t[keep] + lag
    ok = tt < pre.shape[0]
    post[tt[ok], j[keep][ok]] = True
    return post


def frozen_spikes(net, path=FROZEN):
    """E spike times (ms) and cells of the frozen network's saved 50-s run."""
    with np.load(Path(path) / net / "frozen.npz") as d:
        return d["E_time_ms"].astype(np.float64), d["E_cell"].astype(np.int64)


def network_post_trains(net, cells, seconds, *, start_s=0.0, path=FROZEN):
    """Spike trains of chosen E cells (one column each) from the frozen 50-s run.
    Returns (bool [steps, len(cells)], rate of each column in Hz)."""
    t, c = frozen_spikes(net, path)
    steps = steps_of(seconds * 1000.0)
    keep = (t >= start_s * 1000) & (t < (start_s + seconds) * 1000)
    t, c = t[keep] - start_s * 1000, c[keep]
    step = np.minimum(np.rint(t / DT_MS).astype(np.int64), steps - 1)
    cells = np.asarray(cells)
    out = np.zeros((steps, len(cells)), bool)
    order = np.argsort(cells, kind="stable")
    sorted_cells = cells[order]
    lo = np.searchsorted(sorted_cells, c, side="left")
    hi = np.searchsorted(sorted_cells, c, side="right")
    for k in np.flatnonzero(hi > lo):
        out[step[k], order[lo[k]:hi[k]]] = True
    return out, out.sum(axis=0) / seconds


def network_rates(net, seconds=50.0, path=FROZEN):
    """Every E cell's mean rate (Hz) in the frozen 50-s run."""
    _, c = frozen_spikes(net, path)
    return np.bincount(c, minlength=1024) / seconds


def typical_cells(net, n, path=FROZEN):
    """n active E cells (> 1 Hz) closest to the median rate of the active cells."""
    rates = network_rates(net, path=path)
    active = np.flatnonzero(rates > 1.0)
    order = np.argsort(np.abs(rates[active] - np.median(rates[active])), kind="stable")
    return active[order[:n]]


def network_weights(net, variant="vr", path=WEIGHTS):
    """Saved X->E matrices [784, 1024] (uS) of part 4: dict with w_0s, w_10s, w_50s."""
    with np.load(Path(path) / f"{net}__{variant}.npz") as d:
        return {k: d[k].astype(np.float64) for k in d.files}


def network_snapshot(net, variant, presentation=50, path=FROZEN):
    """X->E [784, 1024] (uS) of a final variant's network run after `presentation` 200-ms
    presentations (50 = 10 s), from part 4's cache (it holds every final variant's 0-50 s)."""
    with np.load(Path(path) / net / f"{CONDITION[variant]}.npz") as d:
        return d[f"w_snapshot_{presentation:03d}"].astype(np.float64)


def trained_weights(net, path=WEIGHTS):
    """The trained X->E weights of the existing synapses (uS, flattened)."""
    w = network_weights(net, "vr", path)["w_0s"]
    return w[w > 0]


# ---------------------------------------------------------------------------
# The bench
# ---------------------------------------------------------------------------


def run(cfg, pre, post, w0, *, rng=None, record_every=None):
    """Run one rule (a config from ``config``) on n independent synapses."""
    if cfg["rule"] == "calcium":
        return run_calcium(cfg, pre, post, w0, record_every=record_every)
    return run_stdp(cfg, pre, post, w0, rng=rng, record_every=record_every)


def run_stdp(cfg, pre, post, w0, *, rng=None, record_every=None, floor_fraction=1e-6):
    """Both STDP rules (network_rules.py), n independent synapses at once.

    pre, post: bool [steps, n]; w0: scalar or [n] (uS). Event-driven: only steps
    with a spike are visited, and only the synapses that spiked are touched; traces
    decay exactly over the skipped steps. Returns dict(
        w       final weights,
        up      summed deterministic potentiation (uS),
        down    summed deterministic depression (uS, <= 0),
        noise   summed noise (uS; van Rossum only),
        k_up    summed pairing kernels of potentiation (number of pairs, each
                weighted by exp(-lag/tau)),
        k_down  the same for depression,
        t_ms, w_t   weights at every record_every steps, if asked).
    """
    steps, n = pre.shape
    w = np.broadcast_to(np.asarray(w0, float), (n,)).copy()
    present = w > 0
    tau, w_max = cfg["tau_ms"], cfg["w_max"]
    a_plus, a_minus = cfg["a_plus"], cfg["a_minus"]
    mu_p, mu_m, sigma = cfg["mu_plus"], cfg["mu_minus"], cfg["sigma"]
    restricted = cfg["pairing"] == "restricted"
    if sigma > 0 and rng is None:
        rng = np.random.default_rng(0)
    floor = floor_fraction * w_max
    ads = _Ads(cfg["ads"], n, w_max) if cfg.get("ads") else None
    never = -(10**12)
    last_pre = np.full(n, never, np.int64)
    last_post = np.full(n, never, np.int64)
    pre_trace, pre_seen = np.zeros(n), np.zeros(n, np.int64)  # value just after step pre_seen
    post_trace, post_seen = np.zeros(n), np.zeros(n, np.int64)
    up, down, noise = np.zeros(n), np.zeros(n), np.zeros(n)
    k_up, k_down = np.zeros(n), np.zeros(n)
    rec_t, rec_w = [], []
    next_rec = 0
    events = np.flatnonzero(pre.any(axis=1) | post.any(axis=1))
    for t in events:
        while record_every and next_rec <= t:
            if ads is not None:
                ads.apply(w, np.arange(n), next_rec)  # scaling up to the start of step next_rec
            rec_t.append(next_rec * DT_MS)
            rec_w.append(w.copy())
            next_rec += record_every
        q = np.flatnonzero(post[t])  # cells that fire now
        r = np.flatnonzero(pre[t])  # inputs that arrive now
        if ads is not None:
            ads.apply(w, np.union1d(q, r), t)  # each touched cell's scaling up to the start of this step
        w_start = w.copy() if (q.size and r.size) else w
        if q.size:
            if restricted:
                lag = t - last_pre[q]
                ok = (last_pre[q] > never) & (lag <= t - last_post[q])
                amp = np.where(ok, np.exp(-lag * DT_MS / tau), 0.0)
            else:
                amp = pre_trace[q] * np.exp(-(t - pre_seen[q]) * DT_MS / tau)
            wq = w_start[q]
            det = amp * a_plus * (np.clip(1 - wq / w_max, 0, 1) ** mu_p if mu_p else 1.0)
            d_q = det.copy()
            up[q] += det
            k_up[q] += amp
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
            d_r = det.copy()
            down[r] += det
            k_down[r] += amp
            if sigma > 0:
                nz = amp * sigma * rng.standard_normal(r.size) * wr
                d_r += nz
                noise[r] += nz
        # apply: the sum of both changes, on the start-of-step weight
        touched = np.union1d(q, r)
        delta = np.zeros(touched.size)
        if q.size:
            delta[np.searchsorted(touched, q)] += d_q
        if r.size:
            delta[np.searchsorted(touched, r)] += d_r
        wt = w_start[touched]
        delta = np.where(present[touched], np.maximum(delta, floor - wt), 0.0)
        w[touched] = np.clip(wt + delta, 0.0, w_max)
        if ads is not None and q.size:
            ads.spike(q, t)  # this step's sensor jump and growth (applied at the cell's next visit)
        # spike bookkeeping (after this step's pairing)
        if r.size:
            pre_trace[r] = pre_trace[r] * np.exp(-(t - pre_seen[r]) * DT_MS / tau) + 1.0
            pre_seen[r] = t
            last_pre[r] = t
        if q.size:
            post_trace[q] = post_trace[q] * np.exp(-(t - post_seen[q]) * DT_MS / tau) + 1.0
            post_seen[q] = t
            last_post[q] = t
    if record_every:
        while next_rec < steps:
            if ads is not None:
                ads.apply(w, np.arange(n), next_rec)
            rec_t.append(next_rec * DT_MS)
            rec_w.append(w.copy())
            next_rec += record_every
    if ads is not None:
        ads.apply(w, np.arange(n), steps)  # the scaling of every step, to the end
    out = dict(w=w, up=up, down=down, noise=noise, k_up=k_up, k_down=k_down)
    if ads is not None:
        out["ads_log_factor"] = ads.L.copy()  # summed log scaling of every cell
    if record_every:
        rec_t.append(steps * DT_MS)
        rec_w.append(w.copy())
        out["t_ms"], out["w_t"] = np.array(rec_t), np.array(rec_w)
    return out


class _Ads:
    """van Rossum's per-cell ADS for the event-driven bench (one cell per column).

    State after step `seen` (-1 = before the first step): sensor rate r (Hz), integral
    I (Hz s) and summed log growth L. Between post spikes the three follow closed forms
    (geometric sums), so the bench visits only steps with spikes. `apply` multiplies the
    weights by the growth not yet applied. Network convention (network_rules._homeostasis):
    rate_t = rate_{t-1} d + spike_t 1000/tau; error = goal - rate_t; I += dt error;
    growth_t = dt (beta error + gamma I) (log1p(x) = x to 1e-10 here)."""

    def __init__(self, ads, n, w_max):
        self.w_max = w_max
        self.goal = np.broadcast_to(np.asarray(ads["goal"], float), (n,)).copy()
        self.x = DT_MS / ads["tau_rate_ms"]
        self.d = math.exp(-self.x)
        self.omd = -math.expm1(-self.x)  # 1 - d, exactly
        self.gain = 1000.0 / ads["tau_rate_ms"]
        self.dt_s = DT_MS / 1000.0
        self.beta, self.gamma = ads["beta"], ads["gamma"]
        self.r = self.goal.copy()
        self.I = np.zeros(n)
        self.L = np.zeros(n)
        self.done = np.zeros(n)  # the part of L already applied to the weight
        self.seen = np.full(n, -1, np.int64)

    def advance(self, cols, t):
        """State of `cols` after step t - 1, assuming no post spike after their last update."""
        m = (t - 1 - self.seen[cols]).astype(float)
        if not np.any(m > 0):
            return
        r0, I0, g = self.r[cols], self.I[cols], self.goal[cols]
        G = self.d * (-np.expm1(-m * self.x)) / self.omd  # sum_{i=1..m} d^i
        s1 = m * g - r0 * G  # summed error
        ss = self.d * (m - G) / self.omd  # sum_{j<=m} sum_{i<=j} d^i
        s_int = m * I0 + self.dt_s * (g * m * (m + 1) / 2 - r0 * ss)  # summed integral
        self.L[cols] += self.dt_s * (self.beta * s1 + self.gamma * s_int)
        self.I[cols] = I0 + self.dt_s * s1
        self.r[cols] = r0 * np.exp(-m * self.x)
        self.seen[cols] = t - 1

    def apply(self, w, cols, t):
        """Multiply w[cols] by their growth up to the start of step t."""
        if cols.size == 0:
            return
        self.advance(cols, t)
        w[cols] = np.minimum(w[cols] * np.exp(self.L[cols] - self.done[cols]), self.w_max)
        self.done[cols] = self.L[cols]

    def spike(self, cols, t):
        """Step t for cells that fire in it (their state is after step t - 1)."""
        self.advance(cols, t)
        self.r[cols] = self.r[cols] * self.d + self.gain
        e = self.goal[cols] - self.r[cols]
        self.I[cols] += self.dt_s * e
        self.L[cols] += self.dt_s * (self.beta * e + self.gamma * self.I[cols])
        self.seen[cols] = t


def run_calcium(cfg, pre, post, w0, *, record_every=None):
    """Graupner & Brunel with the two-state strength (calcium_rule.py), n synapses.

    Every step is computed (rho's cubic term acts at every step). Returns dict(w,
    rho, time_above_p_ms, time_above_d_ms, and t_ms, w_t if record_every)."""
    steps, n = pre.shape
    w = np.broadcast_to(np.asarray(w0, float), (n,)).copy()
    rho = np.where(w > 0, cfg["rho0"], 0.0)
    c = np.zeros(n)
    d = cfg["delay_steps"]
    decay = math.exp(-DT_MS / cfg["tau_calcium"])
    s = cfg["b"] - 1.0
    g_p, g_d, th_p, th_d = cfg["gamma_p"], cfg["gamma_d"], cfg["theta_p"], cfg["theta_d"]
    rate = DT_MS / cfg["tau_weight"]
    rho_star, c_pre, c_post, w_max = cfg["rho_star"], cfg["c_pre"], cfg["c_post"], cfg["w_max"]
    rec_t, rec_w = [], []
    above_p, above_d = np.zeros(n), np.zeros(n)
    pre_f, post_f = pre.astype(float), post.astype(float)
    for t in range(steps):
        if record_every and t % record_every == 0:
            rec_t.append(t * DT_MS)
            rec_w.append(w.copy())
        c *= decay
        if t >= d:
            c += c_pre * pre_f[t - d]
        c += c_post * post_f[t]
        hp, hd = c > th_p, c > th_d
        above_p += hp
        above_d += hd
        drift = rho * (1 - rho) * (rho - rho_star) + g_p * (1 - rho) * hp - g_d * rho * hd
        new_rho = np.clip(rho + rate * drift, 0.0, 1.0)
        w = np.minimum(w + w / (1.0 + s * rho) * s * (new_rho - rho), w_max)
        rho = new_rho
    out = dict(w=w, rho=rho, time_above_p_ms=above_p * DT_MS, time_above_d_ms=above_d * DT_MS)
    if record_every:
        rec_t.append(steps * DT_MS)
        rec_w.append(w.copy())
        out["t_ms"], out["w_t"] = np.array(rec_t), np.array(rec_w)
    return out


def contraction(cfg, pre, post, w_center, *, spread=0.1):
    """How fast a rule pulls two copies of a synapse together.

    Two copies of every synapse, at w_center x (1 + spread) and (1 - spread), see
    the same spikes. Whatever the spikes do to both copies alike cancels in their
    difference d; what is left is the rule's pull towards a common weight (its
    restoring force). Returns (fraction of d left at the end, time constant in s:
    -duration / ln(fraction); inf if d does not shrink). Use without noise."""
    n = pre.shape[1]
    w_center = np.broadcast_to(np.asarray(w_center, float), (n,))
    w0 = np.r_[w_center * (1 + spread), w_center * (1 - spread)]
    res = run(cfg, np.concatenate([pre, pre], axis=1), np.concatenate([post, post], axis=1), w0)
    d0 = w0[:n] - w0[n:]
    d1 = res["w"][:n] - res["w"][n:]
    left = float(d1.sum() / d0.sum())
    seconds = pre.shape[0] * DT_MS / 1000.0
    tau = float("inf") if left >= 1 or left <= 0 else -seconds / math.log(left)
    return left, tau


# ---------------------------------------------------------------------------
# Matching Gütig's lambda to van Rossum on given spikes
# ---------------------------------------------------------------------------


def measure(result, w0, kind):
    """A scalar summary of a run: 'net' mean change, 'gross' mean |up| + |down|,
    'abs' mean |change|, 'rms' root mean square change (uS)."""
    w0 = np.broadcast_to(np.asarray(w0, float), result["w"].shape)
    dw = result["w"] - w0
    if kind == "net":
        return float(dw.mean())
    if kind == "gross":
        return float(np.mean(result["up"] - result["down"]))
    if kind == "abs":
        return float(np.mean(np.abs(dw)))
    if kind == "rms":
        return float(np.sqrt(np.mean(dw**2)))
    raise ValueError(kind)


def match_lambda(p, pre, post, w0, *, kind, reference=None, pairing=None, iters=4, rtol=1e-3):
    """Gütig's lambda for which ``measure(kind)`` on these spikes equals van Rossum's.

    reference: the van Rossum value to reach (default: van Rossum without noise on
    the same spikes, so that the deterministic parts are compared). The change of
    Gütig's rule is almost linear in lambda (its weight dependence is weak), so a
    proportional first guess and a few secant steps converge. Returns dict(lam,
    factor = lam / network lambda, reference, reached, steps)."""
    lam0 = p["gutig"]["lam"]
    if reference is None:
        reference = measure(run(vr_config(p, sigma=0.0), pre, post, w0), w0, kind)

    def value(lam):
        return measure(run(gutig_config(p, lam=lam, pairing=pairing), pre, post, w0), w0, kind)

    xs, ys = [lam0], [value(lam0)]
    if ys[0] == 0 or np.sign(ys[0]) != np.sign(reference):
        return dict(lam=float("nan"), factor=float("nan"), reference=reference, reached=ys[0], steps=1)
    xs.append(lam0 * reference / ys[0])
    ys.append(value(xs[-1]))
    for _ in range(iters):
        if abs(ys[-1] - reference) <= rtol * abs(reference) or ys[-1] == ys[-2]:
            break
        nxt = xs[-1] + (reference - ys[-1]) * (xs[-1] - xs[-2]) / (ys[-1] - ys[-2])
        xs.append(max(nxt, 1e-3 * xs[-1]))
        ys.append(value(xs[-1]))
    return dict(lam=xs[-1], factor=xs[-1] / lam0, reference=reference, reached=ys[-1], steps=len(xs))


# ---------------------------------------------------------------------------
# The networks' own spikes
# ---------------------------------------------------------------------------


def sample_synapses(net, n, seed=0, path=WEIGHTS):
    """n existing X->E synapses (input i, E cell j), uniformly at random."""
    w = network_weights(net, "vr", path)["w_0s"]
    pairs = np.argwhere(w > 0)
    pick = np.random.default_rng(seed).choice(len(pairs), n, replace=False)
    return pairs[np.sort(pick)]


def replay_input_spikes(net, inputs, presentations, *, path=FROZEN, common=COMMON):
    """The input spikes the networks saw (bool [presentations * 2000, len(inputs)]).

    Regenerated with the networks' own encoder (common/trained_networks.encode:
    MNIST test image of the stream, the exp022 input rate, the presentation's seed),
    and checked against the SHA-256 that the frozen run stored for every
    presentation. Needs snnlab, the exp022 bank and MNIST (Daria's machine).
    Returns (spikes, report); raises ImportError/OSError if those are missing."""
    if str(common) not in sys.path:
        sys.path.insert(0, str(common))
    import trained_networks as tn  # noqa: E402 - needs snnlab

    pixels, _ = tn.load_mnist()
    conf, diagnostic, _, _ = tn.load_cell(tn.CELLS[net])
    proto = tn.protocol(conf, diagnostic)
    with np.load(Path(path) / net / "frozen.npz") as d:
        images, shas = d["images"], d["input_sha"]
    steps = int(proto["steps"])
    out = np.zeros((presentations * steps, len(inputs)), bool)
    matched = 0
    for index in range(presentations):
        drive = tn.encode(pixels, int(images[index]), proto, index)
        matched += hashlib.sha256(drive.numpy().tobytes()).hexdigest()[:16] == str(shas[index])
        x = np.squeeze(drive.numpy())  # [steps, 784] (a batch axis of 1 removed)
        if x.shape[0] != steps and x.shape[-1] == steps:
            x = x.T
        out[index * steps:(index + 1) * steps] = x.reshape(steps, -1)[:, inputs] > 0
    report = dict(presentations=presentations, sha_matched=int(matched), input_rate_hz=float(proto["input_rate_hz"]),
                  dt_ms=float(proto["dt_ms"]))
    return out, report


def synthetic_inputs(n_inputs, presentations, rng, *, max_rate_hz=25.0, p_on=0.2):
    """Stand-in when the encoder cannot run (no snnlab, bank or MNIST): in every
    200-ms presentation each input is 'on' with probability p_on, at a rate drawn
    uniformly between 20 % and 100 % of max_rate_hz. NOT the networks' spikes."""
    steps = 2000
    out = np.zeros((presentations * steps, n_inputs), bool)
    for index in range(presentations):
        b = np.where(rng.random(n_inputs) < p_on, rng.uniform(0.2, 1.0, n_inputs), 0.0)
        out[index * steps:(index + 1) * steps] = poisson(max_rate_hz * b, steps, n_inputs, rng)
    return out


def network_sample(net, n, seconds, *, seed=1, path_frozen=FROZEN, path_weights=WEIGHTS, common=COMMON):
    """n existing synapses of a network with the spikes they saw in its first
    `seconds`: post = the frozen run's E spikes of each synapse's cell; pre = the
    input spikes regenerated with the network's encoder (checked by SHA-256), or,
    if that is not possible here, synthetic_inputs. Returns dict(syn [n, 2] (input,
    cell), w0, pre, post, source, report)."""
    syn = sample_synapses(net, n, seed=seed, path=path_weights)
    inputs, cells = syn[:, 0], syn[:, 1]
    w0 = network_weights(net, "vr", path_weights)["w_0s"][inputs, cells]
    post, _ = network_post_trains(net, cells, seconds, path=path_frozen)
    presentations = int(round(seconds / 0.2))
    uniq, inverse = np.unique(inputs, return_inverse=True)
    try:
        pre_u, report = replay_input_spikes(net, uniq, presentations, path=path_frozen, common=common)
        source = "replayed" if report["sha_matched"] == presentations else "regenerated (SHA mismatch)"
    except Exception as error:  # noqa: BLE001 - any missing piece means: stand-in inputs
        pre_u = synthetic_inputs(len(uniq), presentations, np.random.default_rng(seed))
        report = dict(error=f"{type(error).__name__}: {error}")
        source = "synthetic"
    return dict(syn=syn, w0=w0, pre=pre_u[:, inverse], post=post, source=source, report=report)


# ---------------------------------------------------------------------------
# Check against the code the networks ran
# ---------------------------------------------------------------------------


def check_against_network_code(params, *, seconds=2.0, n=8, seed=1, common=COMMON):
    """Run common/network_rules.py and common/calcium_rule.py (torch, float64) on the
    same random trains and return the largest |difference| / w0 for each rule
    (noise off; the noise streams of torch and NumPy differ). ADS (vr_ads_no_noise)
    runs with goals 0.5-1.5x each train's rate, so its factor moves; the network applies
    it in steps of 1e-4, the bench continuously (expected difference < 1e-4).

    The network code works on a [n_pre, n_post] matrix. Here the matrix is
    diagonal: synapse (i, i) is the i-th independent pair, and the zeros stay zero
    (existing synapses only), so the copies cannot interact. None if torch is missing."""
    try:
        import torch
    except ImportError:
        return None
    from types import SimpleNamespace

    if str(common) not in sys.path:
        sys.path.insert(0, str(common))
    import calcium_rule as cr
    import network_rules as nr

    rng = np.random.default_rng(seed)
    steps = steps_of(seconds * 1000)
    pre = poisson(rng.uniform(5, 40, n), steps, n, rng)
    post = poisson(rng.uniform(5, 40, n), steps, n, rng)
    w0 = params["w_star_us"] * rng.uniform(0.2, 3.0, n)
    goals = post.sum(axis=0) / seconds * rng.uniform(0.5, 1.5, n)  # ADS goals off the actual rates
    out = {}
    for name in ("vr_no_noise", "vr_ads_no_noise", "gutig", "gutig_x5", "gutig_restricted", "calcium"):
        cfg = config(name, params, goal=goals) if name.startswith("vr_ads") else config(name, params)
        mine = run(cfg, pre, post, w0)["w"]
        if name == "calcium":
            conf = {k: float(cfg[k]) for k in cr.KEYS if k != "delay_steps"}
            conf["delay_steps"] = cfg["delay_steps"]
            module = cr
        else:
            conf = dict(a_plus_us=cfg["a_plus"], a_minus_us=cfg["a_minus"], mu_plus=cfg["mu_plus"],
                        mu_minus=cfg["mu_minus"], tau_ms=cfg["tau_ms"], sigma=0.0, pairing=cfg["pairing"],
                        seed=0, w_max_us=cfg["w_max"], existing_only=True, floor_fraction=1e-6,
                        homeostasis="none", goals_hz=[], goal_hz=0.0, tau_rate_ms=1e5, beta=0.0,
                        gamma=0.0, apply_at=1e-4)
            if cfg.get("ads"):
                a = cfg["ads"]
                conf.update(homeostasis="cell", goals_hz=[float(g) for g in goals], tau_rate_ms=a["tau_rate_ms"],
                            beta=a["beta"], gamma=a["gamma"])
            module = nr
        W = torch.diag(torch.tensor(w0, dtype=torch.float64))
        state = module.initialize(SimpleNamespace(weights=W, config=conf, dt_ms=DT_MS))
        for t in range(steps):
            ctx = SimpleNamespace(weights=W, config=conf, dt_ms=DT_MS, state=state,
                                  pre_spikes=torch.tensor(pre[t][None, :], dtype=torch.float64),
                                  post_spikes=torch.tensor(post[t][None, :], dtype=torch.float64))
            delta, state = module.step(ctx)
            W = (W + delta).clamp(0.0, cfg["w_max"])  # snnlab adds the change and clips
        theirs = torch.diagonal(W).numpy()
        off = float((W - torch.diag(torch.diagonal(W))).abs().max())
        out[name] = dict(max_rel_diff=float(np.max(np.abs(theirs - mine) / w0)), off_diagonal=off,
                         mean_rel_change=float(np.mean(np.abs(mine - w0) / w0)))
        if name.startswith("vr_ads"):  # how much ADS itself moved the weights in this test
            plain = run(config("vr_no_noise", params), pre, post, w0)["w"]
            out[name]["ads_effect"] = float(np.mean(np.abs(mine - plain) / w0))
    return out


# ---------------------------------------------------------------------------
# Section 3's 10-s controls: noise and weight dependence in the networks
# ---------------------------------------------------------------------------

SECTION3 = FOLDER / "data" / "3_trained_networks" / "03_ten_digits"
SECTION3_CONDITIONS = ("vr", "vr_no_noise", "vr_network", "additive_network", "gutig", "calcium")


def pull_and_scatter(w0, w1, w_star):
    """Split a weight change into a part that follows the trained weight and the rest.

    dw = a + b w0 + e, least squares over the given synapses (weights in units of w*).
    b < 0: the change undoes the trained pattern (b = -1: every synapse ends at the same
    weight); b = 0: the pattern is left alone; b > 0: it is amplified. a: the uniform
    shift. SD(e): the change unrelated to the trained weight (noise, pair-count
    fluctuations, differences in rates). Returns dict(b, a, corr, scatter, distance),
    distance = mean |dw| / mean w0."""
    x = np.asarray(w0, float) / w_star
    dw = (np.asarray(w1, float) - np.asarray(w0, float)) / w_star
    b, a = np.polyfit(x, dw, 1)
    e = dw - (a + b * x)
    return dict(b=float(b), a=float(a), corr=float(np.corrcoef(x, dw)[0, 1]), scatter=float(e.std()),
                distance=float(np.abs(dw).mean() / x.mean()))


def section3_controls(net, conditions=SECTION3_CONDITIONS, path=SECTION3):
    """Section 3's 10-s runs of one network (ten digits = the first 10 s of the final runs).

    For each condition: accuracy at 0/5/10 s and the change (pp), the E-rate ratio, and
    pull_and_scatter of the 10-s weights, over the synapses that saw spike pairs (changed
    in Gütig's run). Returns dict(condition -> dict), plus 'n_active'."""
    summary = json.loads((Path(path) / "summary_full.json").read_text())
    w_star = summary["parameters"][net]["w_star_us"]
    with np.load(Path(path) / net / "gutig.npz") as d:
        w0 = d["w_snapshot_000"].astype(np.float64)
        active = (w0 > 0) & (d["w_snapshot_050"] != d["w_snapshot_000"])
    out = dict(n_active=int(active.sum()), w_star=w_star)
    for c in conditions:
        row = summary["rows"][net][c]
        with np.load(Path(path) / net / f"{c}.npz") as d:
            w10 = d["w_snapshot_050"].astype(np.float64)
        out[c] = dict(acc=[row["acc_trained"], row["acc_5 s"], row["acc_10 s"]], dacc=row["acc_change_pp"],
                      rate_ratio=row["E_rate_ratio"], distance_all=row["w_rel_abs_change"],
                      corr_all=row["w_correlation"], **pull_and_scatter(w0[active], w10[active], w_star))
    return out
