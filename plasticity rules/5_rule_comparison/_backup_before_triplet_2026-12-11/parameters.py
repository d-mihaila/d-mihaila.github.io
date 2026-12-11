"""Part 5 — every parameter of every rule, where it comes from, and how it differs from the paper.

Section 0   the networks and the two TARGET WEIGHTS every STDP variant is built around

              r_i   = 25 Hz x <pixel_i>  over the 10,000 test images (input i's mean rate)
              m_ij  = 1 if the trained synapse i -> j exists (w_ij > 0), else 0

            w_star = sum_ij w_ij r_i m_ij / sum_ij r_i m_ij
                     the mean weight that an incoming spike meets (part 4's w*; all cells)

            N      = Dt x mean over the cells j in A of  sum_i r_i m_ij
                     the mean number of input spikes a cell receives in one PING gamma cycle (Dt =
                     WINDOW_MS = 14.4 ms); A = the cells that fire in the frozen network (> ACTIVE_HZ)
            w_info = the w at which n(w) = N, with n(w) the fewest spikes of weight w, spread over Dt,
                     that fire the E cell from rest (spikes_needed). n(w) w = G(Dt) ~ 0.20 uS for
                     Dt = 14.4 ms, so w_info ~ G(Dt) / N (calibration notebook, Figures 2-4)
Section 1   van Rossum (2000): STDP without noise, with and without ADS x100
Section 2   Gütig (2003): lambda x1, nearest-spike pairing
Section 3   Graupner & Brunel (2012): calcium, two fitted sets. calcium_fit: fitted to one pair of spikes
            (Figure 5). calcium_rates: keeps the paper's behaviour under rates (Figure 6) and scales up its
            response to a pair. One set cannot do both (calibration notebook, Figures 5-6).
Variants    the runs: {vr, vr_ads, gutig} x {w_star, w_info}, calcium_fit and calcium_rates, in PING and COBA

The scaling determinant (calibration notebook, Figure 1): ONE PAIR OF SPIKES. At its target weight
every STDP variant changes a weight by +c_d K(Dt) (pre before post) and -c_d K(Dt) (post before pre),
relative to that weight, with c_d = 0.03 (van Rossum's 0.003 x 10) and K = exp(-|Dt| / 20 ms). Gütig's
lambda is set so that his depression per pair at the target equals van Rossum's; the calcium rule is
fitted to the same curve. So every rule moves a weight by the same amount per pair; they differ in
what they do with many pairs and with rates.

Everything is computed from the trained weights and MNIST (data_io); `print_tables()` prints it all.
Only NumPy (and SciPy for the calcium fit) is needed.
"""

from __future__ import annotations

import math
import sys
from functools import lru_cache

import numpy as np

import data_io as io
import rules

sys.path.insert(0, str(io.COMMON))
import plasticity_reference as ref  # noqa: E402  (NumPy/SciPy only: the papers' parameter tables)

# ===========================================================================
# Section 0 — the networks and the target weights
# ===========================================================================

NETWORKS = io.NETWORKS
TARGETS = ("w_star", "w_info")
TARGET_LABELS = {"w_star": "w*", "w_info": "w_info"}
GAMMA_PERIOD_FALLBACK_MS = 14.4  # used only if part 7's volley record is missing


def gamma_period_ms():
    """PING's gamma period: the median time between consecutive I bursts (one per cycle) in the frozen
    PING network, 0-300 s (part 7's volley record; 18,699 cycles, median 14.4 ms, IQR 12.4-16.6 ms)."""
    try:
        return float(np.median(io.load_ping_cycle_lengths()))
    except (OSError, KeyError):
        return GAMMA_PERIOD_FALLBACK_MS


WINDOW_MS = gamma_period_ms()  # the window for w_info: one PING gamma cycle (both networks)
K_STDP = 10.0  # both STDP rules run 10x faster than van Rossum's paper (part 4's choice, kept)
K_ADS = 100.0  # ADS runs 100x faster than the paper (part 4's final choice, kept)
EXPECTED = {  # checked by check(); recomputed from the weights and MNIST every time
    "ping": dict(w_star=0.0352523, w_info=0.00607323),
    "coba": dict(w_star=0.0239296, w_info=0.0255569),
}


@lru_cache(maxsize=None)
def protocol():
    return io.load_protocol("ping")


@lru_cache(maxsize=None)
def trained(network):
    """The trained X -> E matrix (float64 [784, 1024], uS)."""
    w = io.load_trained_weights(network)
    w.setflags(write=False)
    return w


@lru_cache(maxsize=None)
def mnist():
    pixels, labels = io.load_mnist()
    return pixels, labels


def mean_pixel_rates():
    """Every input's mean rate (Hz) over the 10,000 test images."""
    pixels, _ = mnist()
    return protocol()["input_rate_hz"] * pixels.astype(np.float64).mean(axis=0)


def w_star(network):
    """w*: the trained weights of the existing synapses, each weighted by its input's mean rate.

    Equivalently, the mean weight that an incoming spike meets. If every synapse that sees input
    relaxed to w*, each cell would keep its mean drive (part 4). Both STDP rules have their fixed
    point there in the w* variants."""
    w = trained(network)
    weight = (w > 0) * mean_pixel_rates()[:, None]
    return float((w * weight).sum() / weight.sum())


def w_max_trained(network):
    return float(trained(network).max())


# --- the single E cell: how many input spikes make it fire ---------------------------------------


def _fires(w, n, window_ms, tail_ms=60.0):
    """Does an E cell at rest fire when n spikes of weight w (uS) arrive evenly spread over window_ms?

    w, n: arrays of one shape. The cell is the networks' E cell (data_io.E_CELL; AMPA 2 ms; the
    conductance jumps by w per spike), integrated with exponential Euler at dt = 0.1 ms like snnlab's
    COBA LIF. window_ms = 0: all n spikes in one step."""
    cell = io.E_CELL
    dt = rules.DT_MS
    w = np.asarray(w, float)
    n = np.asarray(n, float)
    m = max(1, int(round(window_ms / dt)))
    steps = m + int(round(tail_ms / dt))
    v = np.full(w.shape, cell["resting_mv"])
    g = np.zeros(w.shape)
    fired = np.zeros(w.shape, bool)
    decay = math.exp(-dt / protocol()["tau_ampa_ms"])
    gl, el, ee, c = cell["leak_us"], cell["resting_mv"], cell["exc_reversal_mv"], cell["capacitance_nf"]
    for t in range(steps):
        g *= decay
        if t < m:
            g += (np.floor((t + 1) * n / m) - np.floor(t * n / m)) * w  # spikes arriving in this step
        gt = gl + g
        v_inf = (gl * el + g * ee) / gt
        v = v_inf + (v - v_inf) * np.exp(-dt * gt / c)
        fired |= v >= cell["threshold_mv"]
        if fired.all():
            break
    return fired


def spikes_needed(w, window_ms=WINDOW_MS):
    """The smallest number of input spikes of weight w (spread evenly over window_ms) that fire the cell."""
    w = np.atleast_1d(np.asarray(w, float))
    lo, hi = np.zeros(w.shape), np.ones(w.shape)
    for _ in range(40):
        f = _fires(w, hi, window_ms)
        if f.all():
            break
        lo = np.where(f, lo, hi)
        hi = np.where(f, hi, 2 * hi)
    while np.any(hi - lo > 1):
        gap = hi - lo > 1
        mid = np.floor((lo + hi) / 2)
        f = _fires(w, mid, window_ms)
        hi = np.where(gap & f, mid, hi)
        lo = np.where(gap & ~f, mid, lo)
    return hi


def weight_needed(n, window_ms=WINDOW_MS, iters=50):
    """The smallest weight (uS) at which n spikes (spread evenly over window_ms) fire the cell."""
    n = np.atleast_1d(np.asarray(n, float))
    lo, hi = np.full(n.shape, 1e-7), np.full(n.shape, 10.0)
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        f = _fires(mid, n, window_ms)
        hi = np.where(f, mid, hi)
        lo = np.where(f, lo, mid)
    return hi


def incoming_rates(network):
    """Rate (Hz) of the input spikes each E cell receives through its existing synapses, per image:
    [10000 images, 1024 cells] = sum over inputs of 25 Hz x pixel x (synapse exists)."""
    pixels, _ = mnist()
    present = (trained(network) > 0).astype(np.float64)
    # float64, and Accelerate's spurious floating-point flags in matmul (macOS, NumPy 2) silenced; checked below
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        rates = protocol()["input_rate_hz"] * (pixels.astype(np.float64) @ present)
    if not np.all(np.isfinite(rates)):
        raise FloatingPointError("the input rates are not finite")
    return rates


W_INFO_CELLS = "active"  # "active": the E cells that fire in the frozen network (> ACTIVE_HZ); "all": every E cell
ACTIVE_HZ = 1.0  # a cell below 1 Hz fires < 1 spike in 5 presentations: it gets no STDP updates (no post spikes)
W_INFO_STAT = "mean"  # "mean" or "median" of the expected input count over (cell, image) pairs


def active_cells(network, threshold_hz=ACTIVE_HZ):
    """The E cells whose rate in the frozen network's first 50 s exceeds threshold_hz (ADS's goals)."""
    return io.load_ads_goals(network) > threshold_hz


@lru_cache(maxsize=None)
def incoming_summary(network, window_ms=WINDOW_MS, cells="all"):
    """Mean, median and spread of the number of input spikes an E cell receives in window_ms, over every
    (cell, image) pair; cells: "all" or "active" (active_cells)."""
    counts = incoming_rates(network).astype(np.float64) * window_ms / 1000.0
    if cells == "active":
        counts = counts[:, active_cells(network)]
    return dict(mean=float(counts.mean()), median=float(np.median(counts)),
                p10=float(np.percentile(counts, 10)), p90=float(np.percentile(counts, 90)),
                sd_over_cells=float(counts.mean(axis=0).std()), sd_over_images=float(counts.mean(axis=1).std()))


def weight_for_count(count, window_ms=WINDOW_MS):
    """The weight at which `count` spikes in window_ms just fire the cell; a non-integer count is
    interpolated between its two integer neighbours on log w."""
    count = float(count)
    lo_n, hi_n = max(1.0, math.floor(count)), max(1.0, math.ceil(count))
    w_lo, w_hi = weight_needed(np.array([lo_n, hi_n]), window_ms)
    if hi_n == lo_n:
        return float(w_lo)
    f = (count - lo_n) / (hi_n - lo_n)
    return float(math.exp((1 - f) * math.log(w_lo) + f * math.log(w_hi)))


@lru_cache(maxsize=None)
def w_info(network, window_ms=WINDOW_MS, cells=W_INFO_CELLS, stat=W_INFO_STAT):
    """w_info: the weight at which the mean (or median) number of input spikes an E cell receives in
    window_ms, over the active cells (or all) and every test image, just fires it from rest."""
    return weight_for_count(incoming_summary(network, window_ms, cells)[stat], window_ms)


def w_info_terms(network, window_ms=WINDOW_MS, cells=W_INFO_CELLS):
    """The pieces of both formulas (module docstring): R (Hz), f (the rate-weighted share of the input that
    reaches a cell), N, G = w_info N, D = mean conductance delivered per cycle (Dt sum_i w_ij r_i, over the
    same cells), w_star over those cells, w_info."""
    w = trained(network)
    m = w > 0
    r = mean_pixel_rates()
    cols = active_cells(network) if cells == "active" else np.ones(w.shape[1], bool)
    r_cell = (m[:, cols] * r[:, None]).sum(axis=0)
    n_mean = window_ms / 1000.0 * r_cell.mean()
    wi = w_info(network, window_ms, cells)
    d = window_ms / 1000.0 * (w[:, cols] * r[:, None]).sum(axis=0).mean()
    ws_cells = float((w[:, cols] * r[:, None] * m[:, cols]).sum() / (r[:, None] * m[:, cols]).sum())
    return dict(cells=int(cols.sum()), R_hz=float(r.sum()), f=float(r_cell.mean() / r.sum()), N=float(n_mean),
                G_us=float(wi * n_mean), D_us=float(d), w_star_cells_us=ws_cells, w_info_us=float(wi))


def target_weight(network, target):
    return w_star(network) if target == "w_star" else w_info(network)


def assert_targets(rtol=1e-4):
    """Stop if a recomputed target differs from EXPECTED by more than rtol."""
    for (net, t), (value, diff) in check().items():
        if not np.isfinite(value) or (diff is not None and diff > rtol):
            raise RuntimeError(f"{net} {t} = {value} differs from parameters.EXPECTED ({diff})")


def check():
    """Recompute the targets and compare them with EXPECTED (relative difference)."""
    out = {}
    for net in NETWORKS:
        for t in TARGETS:
            expected = EXPECTED[net][t]
            value = target_weight(net, t)
            out[(net, t)] = (value, None if expected is None else abs(value / expected - 1))
    return out


# ===========================================================================
# Section 1 — van Rossum, Bi & Turrigiano (2000)
# ===========================================================================

PAPER_VR = dict(
    c_p_us=7e-6,  # 7 pS potentiation per pair
    c_d=0.003,  # relative depression per pair
    sigma=0.015,  # multiplicative noise
    tau_ms=20.0,
    w_max_us=None,  # no upper bound
    pairing="nearest spike",
)
PAPER_ADS = dict(tau_rate_ms=1e5, beta=4e-5, gamma=1e-7, goal_hz=20.0)  # beta /s/Hz, gamma /s^2/Hz
VR_CAP = 4.0  # safety cap: 4 x the largest trained weight (the paper needs none)


def vanrossum(network, target):
    """van Rossum's STDP as part 5 runs it: no noise, nearest spike, fixed point at the target."""
    w_t = target_weight(network, target)
    c_d = PAPER_VR["c_d"] * K_STDP
    return dict(
        c_d=c_d,
        c_p_us=c_d * w_t,  # c_p / c_d = w_target: the fixed point under uncorrelated pairs
        sigma=0.0,  # no noise (part 5's choice)
        tau_ms=PAPER_VR["tau_ms"],
        w_max_us=VR_CAP * w_max_trained(network),
        pairing=rules.PAIRING,
        target=target,
        w_target_us=w_t,
    )


def ads():
    """van Rossum's ADS (Eq. 3) x100, one sensor per E cell; the goal is each cell's frozen rate."""
    return dict(
        tau_rate_ms=PAPER_ADS["tau_rate_ms"] / K_ADS,  # 100 s -> 1 s
        beta=PAPER_ADS["beta"] * K_ADS,  # x100
        gamma=PAPER_ADS["gamma"] * K_ADS**2,  # x10^4 (the integral term scales with k^2)
        apply_at=1e-4,  # float32-safe application in log steps (network_rules)
    )


# ===========================================================================
# Section 2 — Gütig, Aharonov, Rotter & Sompolinsky (2003)
# ===========================================================================

PAPER_GUTIG = dict(
    alpha=1.05,  # their main value
    tau_ms=20.0,
    mu="0 to 1 (swept)",
    lam=1e-3,  # the linear Poisson neuron (Fig. 2A); 3e-3 for mu = 0
    w_max="1 (weights normalised to [0, 1])",
    pairing="all to all",
)


def gutig(network, target, lam_factor=1.0):
    """Gütig's rule as part 5 runs it: alpha = 1.05, mu puts his fixed point at the target, lambda x1
    matches van Rossum's depression per pair at the target, nearest-spike pairing."""
    w_t = target_weight(network, target)
    w_max = w_max_trained(network)
    w_hat = w_t / w_max
    alpha = PAPER_GUTIG["alpha"]
    if not 0 < w_hat < 0.5:
        raise ValueError(f"{network} {target}: Gütig's fixed point needs w_target / w_max < 0.5 (is {w_hat:.3f})")
    mu = math.log(alpha) / math.log((1 - w_hat) / w_hat)  # 1 / (1 + alpha^(1/mu)) = w_hat
    c_d = PAPER_VR["c_d"] * K_STDP
    lam = c_d * w_t / (alpha * w_max * w_hat**mu)  # alpha lam w_max w_hat^mu = c_d w_target
    return dict(lam=lam * lam_factor, lam_factor=lam_factor, alpha=alpha, mu=mu, tau_ms=PAPER_GUTIG["tau_ms"],
                w_max_us=w_max, w_hat_target=w_hat, pairing=rules.PAIRING, target=target, w_target_us=w_t)


# ===========================================================================
# Section 3 — Graupner & Brunel (2012), calcium
# ===========================================================================

PAPER_CALCIUM = dict(ref.GB_TABLE_S2["cortical_slices"])  # SI Table S2, Sjöström et al. (2001); tau in ms
FIXED_FROM_PAPER = ("theta_d", "rho_star", "beta", "b", "tau_weight")  # kept; theta_d = 1 sets the calcium unit
# The fit to Figure 1 (calibration notebook, fit_calcium(); the numbers are pasted here so a run never refits):
#   target: +-c_d K(Dt) relative change per pair (van Rossum at his target), |Dt| <= 100 ms
#   free:   C_pre, C_post, theta_p, tau_Ca, D, gamma_p
#   tied:   gamma_d (rules.balanced_gamma_d): one isolated post spike leaves the weight unchanged, exactly,
#           in the rule as it runs (dt = 0.1 ms; inside the fit the continuous-time tie, which is smooth)
#   bounds: C_pre <= theta_d / 2: pre spikes alone (even two at once) never reach theta_d, so there is
#           no plasticity without post spikes (like the STDP rules); C_post > theta_p (the DP region)
#   penalty: the summed change over all Dt is 0, like van Rossum's at his target (equal areas)
CALCIUM_FIT_SETTINGS = dict(c_pre_max=0.5, net_area_weight=3.0, dt_max_ms=100.0, step_ms=0.25)

# The second set, calcium_rates: the paper's behaviour under uncorrelated firing kept, the pair response scaled up.
#   Rate protocol (Figure 6): each synapse gets its own Poisson pre train at RATE_PROTOCOL["pre_hz"] (an MNIST
#   input's mean rate) and its own Poisson post train at 1-40 Hz; the initial drift is the mean relative weight
#   change per second over the first RATE_PROTOCOL["seconds"] s (rules.calcium_drift).
#   target: the paper's cortical set's initial drift x k (k = 1: the same %/s), and the Figure 5 pair curve
#   free:   C_pre, C_post, theta_p / C_post (>= 1.03: one post spike alone stays below theta_p, as in the paper),
#           tau_Ca, D, gamma_p, gamma_d (not tied: one isolated post spike depresses, as in the paper)
#   bounds: C_pre <= theta_d / 2, as calcium_fit
# fit_calcium_rates() on 4 Dec 2026 (k = 1, rate and pair terms weighted equally, 12 starts; ~2 min). The rate
# curve then matches the paper's within 0.3 %/s at every post rate in the rule as it runs (Figure 6), and a
# lone post spike depresses by 0.35 % (paper: 0.32 %). Its pair curve has no post-before-pre lobe (Figure 5).
RATE_PROTOCOL = dict(pre_hz=3.31, post_hz=(1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0), seconds=2.0, synapses=300, seed=2)


def rate_trains(protocol=None):
    """The rate protocol's spike trains: {post rate: (pre trains, post trains)}, seeded (common random numbers)."""
    q = dict(RATE_PROTOCOL, **(protocol or {}))
    rng = np.random.default_rng(q["seed"])
    return {f: (rules.poisson_times(q["pre_hz"], q["seconds"], q["synapses"], rng),
                rules.poisson_times(f, q["seconds"], q["synapses"], rng)) for f in q["post_hz"]}


def rate_curve(p, trains=None, protocol=None):
    """Initial drift (relative change per s) at every post rate of the protocol, continuous time."""
    q = dict(RATE_PROTOCOL, **(protocol or {}))
    trains = trains or rate_trains(q)
    return np.array([rules.calcium_drift(p, *trains[f], q["seconds"]) for f in q["post_hz"]])


def fit_calcium_rates(k=1.0, w_rate=1.0, starts=12, seed=11, polish=2):
    """Fit calcium_rates: the paper's rate curve x k and the Figure 5 pair curve (least squares, multi-start).

    Returns (parameters, report). Each start is a short local fit; the best `polish` are refined."""
    from scipy.optimize import least_squares

    trains = rate_trains()
    target_rate = k * rate_curve(PAPER_CALCIUM, trains)
    dts = np.r_[np.arange(-100, 0, 1.0) + 0.5, np.arange(0, 100, 1.0) + 0.5]
    target_pair = figure1_target(dts)

    def params(x):
        c_pre, c_post, ratio, tau_ca, delay, g_p, g_d = x
        return dict(PAPER_CALCIUM, c_pre=c_pre, c_post=c_post, theta_p=c_post * ratio, tau_calcium=tau_ca,
                    delay_ms=delay, gamma_p=g_p, gamma_d=g_d, sigma=0.0)

    def residuals(x):
        p = params(x)
        pair = (rules.calcium_pair_change(p, dts) - target_pair) / np.abs(target_pair).max() / np.sqrt(dts.size)
        rate = (rate_curve(p, trains) - target_rate) / np.abs(target_rate).max() / np.sqrt(target_rate.size)
        return np.r_[pair, w_rate * rate]

    lb = [0.05, 1.01, 1.03, 2.0, 0.0, 1.0, 1.0]
    ub = [0.5, 6.0, 3.0, 100.0, 30.0, 1e6, 1e6]
    rng = np.random.default_rng(seed)
    first = []
    for _ in range(starts):
        x0 = [rng.uniform(0.3, 0.5), rng.uniform(1.05, 2.0), rng.uniform(1.05, 1.5), rng.uniform(4, 25),
              rng.uniform(0, 6), 10 ** rng.uniform(3, 4.3), 10 ** rng.uniform(2.5, 3.8)]
        first.append(least_squares(residuals, x0, bounds=(lb, ub), x_scale="jac", max_nfev=25))
    first.sort(key=lambda r: r.cost)
    best = min((least_squares(residuals, r.x, bounds=(lb, ub), x_scale="jac", max_nfev=120) for r in first[:polish]),
               key=lambda r: r.cost)
    p = params(best.x)
    rate = rate_curve(p, trains)
    report = dict(k=k, w_rate=w_rate, pair_rms_pp=float(100 * np.sqrt(np.mean((rules.calcium_pair_change(p, dts) - target_pair) ** 2))),
                  rate_rms_pct_per_s=float(100 * np.sqrt(np.mean((rate - target_rate) ** 2))),
                  rate=(100 * rate).tolist(), target_rate=(100 * target_rate).tolist(),
                  isolated_post_pct=100 * rules.isolated_spike_change(p)["post"])
    return p, report


CALCIUM_RATES_X1 = dict(
    PAPER_CALCIUM,
    c_pre=0.499679,
    c_post=1.06041,
    theta_p=1.09229,  # = 1.030 C_post: one post spike alone stays below theta_p
    tau_calcium=5.93125,  # ms
    delay_ms=2.5,
    gamma_p=10149.7,
    gamma_d=4379.24,
    sigma=0.0,  # no noise
)


def figure1_target(dt_ms):
    """The scaling determinant: relative change per pair at the target weight, +-c_d K(Dt)."""
    dt_ms = np.asarray(dt_ms, float)
    c_d = PAPER_VR["c_d"] * K_STDP
    k = np.exp(-np.abs(dt_ms) / PAPER_VR["tau_ms"])
    return np.where(dt_ms > 0, c_d * k, np.where(dt_ms < 0, -c_d * k, 0.0))


def _calcium_from(x):
    c_pre, c_post, theta_p, tau_ca, delay, gamma_p = x
    p = dict(PAPER_CALCIUM, c_pre=c_pre, c_post=c_post, theta_p=theta_p, tau_calcium=tau_ca, delay_ms=delay,
             gamma_p=gamma_p)
    p["gamma_d"] = rules.balanced_gamma_d(p, discrete=False)  # smooth tie inside the fit (fit_calcium
    return p                                                    # then sets the discrete one)


def fit_calcium(c_pre_max=0.5, net_area_weight=3.0, dt_max_ms=100.0, step_ms=0.25):
    """Fit the calcium rule's per-pair curve to figure1_target (least squares, multi-start).

    Returns (parameters, report). c_pre_max=0.999, net_area_weight=0 is the unconstrained fit."""
    from scipy.optimize import least_squares

    h = step_ms
    dts = np.r_[np.arange(-dt_max_ms, 0, h) + h / 2, np.arange(0, dt_max_ms, h) + h / 2]
    target = figure1_target(dts)
    scale = np.sqrt(dts.size)

    def residuals(x):
        y = rules.calcium_pair_change(_calcium_from(x), dts)
        net = y.sum() * h / (np.abs(target).sum() * h / 2)  # net area / one side's target area
        return np.r_[y - target, net_area_weight * net * scale * np.abs(target).max()]

    lb = [0.05, 1.31, 1.01, 2.0, 0.0, 1.0]
    ub = [c_pre_max, 10.0, 5.0, 100.0, 30.0, 1e6]
    best = None
    for c_pre in (0.3, 0.45, 0.6, 0.8, 0.95):
        c_pre = min(c_pre, 0.99 * c_pre_max)
        for c_post in (1.5, 2.5, 4.0):
            for theta_p in (1.1, 1.3, 2.0):
                for delay in (2.0, 8.0, 15.0):
                    for tau_ca in (10.0, 20.0, 30.0):
                        x0 = [c_pre, max(c_post, theta_p + 0.05), theta_p, tau_ca, delay, 3000.0]
                        r = least_squares(residuals, x0, bounds=(lb, ub), x_scale="jac")
                        if best is None or r.cost < best.cost:
                            best = r
    p = _calcium_from(best.x)
    p["gamma_d"] = rules.balanced_gamma_d(p, discrete=True)  # exact for the rule as it runs (dt = 0.1 ms)
    report = calcium_report(p, dt_max_ms=dt_max_ms, step_ms=step_ms)
    report["settings"] = dict(c_pre_max=c_pre_max, net_area_weight=net_area_weight, dt_max_ms=dt_max_ms, step_ms=step_ms)
    return p, report


def calcium_report(p, dt_max_ms=100.0, step_ms=0.25):
    """How close a calcium set's one-pair curve is to figure1_target: RMS (continuous and as it runs), each side's
    area, the peaks (the discrete rule, 1-ms grid), and the largest continuous-vs-discrete difference."""
    h = step_ms
    dts = np.r_[np.arange(-dt_max_ms, 0, h) + h / 2, np.arange(0, dt_max_ms, h) + h / 2]
    y = rules.calcium_pair_change(p, dts)
    d_bench = np.arange(-dt_max_ms, dt_max_ms + 1e-9, 1.0)
    pre, post = rules.pair_columns(d_bench)
    y_disc = rules.run_calcium(p, pre, post, 1.0)["w"] - 1.0
    target_b = figure1_target(d_bench)
    return dict(rms_pp=float(100 * np.sqrt(np.mean((y - figure1_target(dts)) ** 2))),
                rms_discrete_pp=float(100 * np.sqrt(np.mean((y_disc - target_b) ** 2))),
                max_continuous_vs_discrete_pp=float(100 * np.abs(rules.calcium_pair_change(p, d_bench) - y_disc).max()),
                area_up=float(y_disc[d_bench > 0].sum() / target_b[d_bench > 0].sum()),
                area_down=float(y_disc[d_bench < 0].sum() / target_b[d_bench < 0].sum()),
                peak_up_pct=float(100 * y_disc.max()), peak_up_at_ms=float(d_bench[np.argmax(y_disc)]),
                peak_down_pct=float(100 * y_disc.min()), peak_down_at_ms=float(d_bench[np.argmin(y_disc)]))


def calcium(network, which="fit"):
    """The calcium rule for one network: "fit" (one pair, Figure 5), "rates" (the paper's rate behaviour,
    Figure 6) or "paper" (the paper's cortical set).

    Every weight is its own synapse with w0 = w_trained / (1 + (b - 1) rho0); the simulation's w_max
    only needs to exceed every reachable weight (1.01 x the largest factor x the largest weight)."""
    p = dict({"fit": CALCIUM_FIT, "rates": CALCIUM_RATES, "paper": PAPER_CALCIUM}[which])
    rho0 = rules.rho0_of(p)
    names = {"fit": "fitted to one pair (Figure 5)", "rates": "paper's rate behaviour (Figure 6)",
             "paper": "cortical_slices (paper)"}
    return dict(set=names[which], params=p, rho0=rho0,
                w_max_us=1.01 * rules.reachable_factors(p, rho0)[1] * w_max_trained(network))


# ===========================================================================
# The variants that run (run_plasticity.py) and their look in every figure
# ===========================================================================

VARIANTS = {
    "frozen": dict(rule=None, label="frozen (no plasticity)"),
    "vr__w_star": dict(rule="vanrossum", target="w_star", homeostasis="none",
                       label="van Rossum, no noise, no ADS — w*"),
    "vr_ads__w_star": dict(rule="vanrossum", target="w_star", homeostasis="cell",
                           label="van Rossum, no noise, + ADS ×100 — w*"),
    "gutig__w_star": dict(rule="gutig", target="w_star", label="Gütig λ×1, nearest spike — w*"),
    "vr__w_info": dict(rule="vanrossum", target="w_info", homeostasis="none",
                       label="van Rossum, no noise, no ADS — w_info"),
    "vr_ads__w_info": dict(rule="vanrossum", target="w_info", homeostasis="cell",
                           label="van Rossum, no noise, + ADS ×100 — w_info"),
    "gutig__w_info": dict(rule="gutig", target="w_info", label="Gütig λ×1, nearest spike — w_info"),
    "calcium_fit": dict(rule="calcium", set="fit", label="calcium, fitted to one pair (Figure 5)"),
    "calcium_rates": dict(rule="calcium", set="rates", label="calcium, the paper's rate behaviour, pair peak 3 % (Figure 6)"),
    "calcium_paper": dict(rule="calcium", set="paper", label="calcium, paper's cortical set (reference only)"),
}
RUN = ("vr__w_star", "vr_ads__w_star", "gutig__w_star", "vr__w_info", "vr_ads__w_info", "gutig__w_info",
       "calcium_fit", "calcium_rates")
# The colours and line styles of every variant are in style.py (one place for every figure).


def variant_params(network, variant):
    """Everything a run needs for one variant: the rule, its parameters and (van Rossum + ADS) the scaling."""
    spec = VARIANTS[variant]
    out = dict(variant=variant, network=network, rule=spec["rule"], homeostasis=spec.get("homeostasis", "none"),
               existing_only=True, label=spec["label"])
    if spec["rule"] is None:
        return out
    if spec["rule"] == "calcium":
        out["calcium"] = calcium(network, spec["set"])
        return out
    out["target"] = spec["target"]
    out["w_target_us"] = target_weight(network, spec["target"])
    if spec["rule"] == "vanrossum":
        out["vanrossum"] = vanrossum(network, spec["target"])
        if out["homeostasis"] == "cell":
            out["scaling"] = ads()
    else:
        out["gutig"] = gutig(network, spec["target"])
    return out


def stdp_config(network, variant):
    """The shared STDP form (rules.py) of a van Rossum or Gütig variant, for the two-cell bench."""
    p = variant_params(network, variant)
    return rules.vanrossum_stdp(p["vanrossum"]) if p["rule"] == "vanrossum" else rules.gutig_stdp(p["gutig"])


# ===========================================================================
# Tables: paper against part 5
# ===========================================================================


def comparison_rows(network):
    """(rule, parameter, paper, part 5 at w*, part 5 at w_info, why) for one network."""
    vs, vi = vanrossum(network, "w_star"), vanrossum(network, "w_info")
    gs, gi = gutig(network, "w_star"), gutig(network, "w_info")
    s = ads()
    ca = calcium(network)["params"]
    cr = calcium(network, "rates")["params"]
    pc = PAPER_CALCIUM
    f = lambda x, fmt="{:.4g}": fmt.format(x) if isinstance(x, (int, float)) else str(x)  # noqa: E731
    rows = [
        ("target", "w_target (uS)", "—", f(vs["w_target_us"]), f(vi["w_target_us"]),
         "w*: rate-weighted mean trained weight; w_info: the active cells' mean input in one gamma cycle just fires a cell"),
        ("van Rossum", "c_d", f(PAPER_VR["c_d"]), f(vs["c_d"]), f(vi["c_d"]), "x10 speed (K_STDP)"),
        ("van Rossum", "c_p (uS)", f(PAPER_VR["c_p_us"]), f(vs["c_p_us"]), f(vi["c_p_us"]),
         "c_d x w_target: fixed point at the target (x10 speed, x w_target / 2.3 nS)"),
        ("van Rossum", "sigma", f(PAPER_VR["sigma"]), "0", "0", "no noise (part 5)"),
        ("van Rossum", "tau (ms)", f(PAPER_VR["tau_ms"]), f(vs["tau_ms"]), f(vi["tau_ms"]), "same"),
        ("van Rossum", "w_max (uS)", "none", f(vs["w_max_us"]), f(vi["w_max_us"]), "safety cap 4 x largest trained weight"),
        ("van Rossum", "pairing", PAPER_VR["pairing"], vs["pairing"], vi["pairing"], "same"),
        ("ADS", "tau_a (s)", f(PAPER_ADS["tau_rate_ms"] / 1000), f(s["tau_rate_ms"] / 1000), f(s["tau_rate_ms"] / 1000),
         "x100 (K_ADS)"),
        ("ADS", "beta (/s/Hz)", f(PAPER_ADS["beta"]), f(s["beta"]), f(s["beta"]), "x100"),
        ("ADS", "gamma (/s^2/Hz)", f(PAPER_ADS["gamma"]), f(s["gamma"]), f(s["gamma"]), "x100^2"),
        ("ADS", "goal (Hz)", f(PAPER_ADS["goal_hz"]), "each cell's frozen rate", "each cell's frozen rate",
         "holds every cell at its trained activity"),
        ("Gütig", "alpha", f(PAPER_GUTIG["alpha"]), f(gs["alpha"]), f(gi["alpha"]), "same"),
        ("Gütig", "tau (ms)", f(PAPER_GUTIG["tau_ms"]), f(gs["tau_ms"]), f(gi["tau_ms"]), "same"),
        ("Gütig", "w_max (uS)", PAPER_GUTIG["w_max"], f(gs["w_max_us"]), f(gi["w_max_us"]), "largest trained weight"),
        ("Gütig", "w_target / w_max", "—", f(gs["w_hat_target"]), f(gi["w_hat_target"]), ""),
        ("Gütig", "mu", PAPER_GUTIG["mu"], f(gs["mu"]), f(gi["mu"]), "solved: fixed point at the target"),
        ("Gütig", "lambda", f(PAPER_GUTIG["lam"]), f(gs["lam"]), f(gi["lam"]),
         "x1: depression per pair at the target = van Rossum's (Figure 1)"),
        ("Gütig", "pairing", PAPER_GUTIG["pairing"], gs["pairing"], gi["pairing"], "nearest spike, as van Rossum (part 5)"),
    ]
    for key, label in (("c_pre", "C_pre"), ("c_post", "C_post"), ("theta_d", "theta_d"), ("theta_p", "theta_p"),
                       ("tau_calcium", "tau_Ca (ms)"), ("delay_ms", "D (ms)"), ("gamma_d", "gamma_d"),
                       ("gamma_p", "gamma_p"), ("tau_weight", "tau (ms)"), ("b", "b"), ("beta", "beta (rho0 = 1 - beta)")):
        why = "kept from the paper" if key in FIXED_FROM_PAPER else "fitted (pair: Fig 5; rates: Fig 5 + Fig 6)"
        if key == "gamma_d":
            why = "pair set: tied, a lone post spike changes nothing; rates set: fitted"
        rows.append(("calcium", label, f(pc[key]), "pair " + f(ca[key]), "rates " + f(cr[key]), why))
    rows.append(("calcium", "noise sigma", f(pc["sigma"]), "pair 0", "rates 0", "no noise"))
    return rows


def print_tables(networks=NETWORKS):
    for net in networks:
        rows = comparison_rows(net)
        widths = [max(len(str(r[i])) for r in rows) for i in range(5)]
        head = ("rule", "parameter", "paper", "part 5, w* (calcium: pair set)", "part 5, w_info (calcium: rates set)")
        print(f"\n{io.LABELS[net]}")
        print("  ".join(h.ljust(w) for h, w in zip(head, widths)) + "  why")
        for r in rows:
            print("  ".join(str(x).ljust(w) for x, w in zip(r[:5], widths)) + "  " + r[5])


# The fitted calcium set: fit_calcium(**CALCIUM_FIT_SETTINGS), 4 Dec 2026 (calibration notebook, Figure 5); the
# fitted values rounded to 6 digits, then gamma_d tied exactly for the rule as it runs (dt = 0.1 ms).
# The discrete rule: RMS 0.37 percentage points from +-3 % K(Dt) (|Dt| <= 100 ms); areas 80 % (pre before
# post) and 75 % (post before pre) of the target's; peaks +2.3 % at +3 ms and -2.9 % at -14 ms.
# C_pre sits on its bound (theta_d / 2).
CALCIUM_FIT = dict(
    PAPER_CALCIUM,
    c_pre=0.499996,
    c_post=4.14679,
    theta_p=2.73214,
    tau_calcium=15.9949,  # ms
    delay_ms=8.7818,
    gamma_p=8782.99,
    gamma_d=2302.3077853527507,  # rules.balanced_gamma_d: an isolated post spike changes nothing
    sigma=0.0,  # no noise
)


# For comparison only (calibration notebook, Figure 5): the pair fit without the bound on C_pre and without the
# area penalty, fit_calcium(c_pre_max=0.999, net_area_weight=0.0). Two pre spikes within ~78 ms would cross
# theta_d on their own, so it is not run.
CALCIUM_FIT_UNBOUNDED = dict(
    PAPER_CALCIUM,
    c_pre=0.999,
    c_post=3.6725,
    theta_p=2.65183,
    tau_calcium=11.2995,
    delay_ms=7.14634,
    gamma_p=7179.14,
    gamma_d=1709.564607140707,
    sigma=0.0,
)


# The rate set as it runs: CALCIUM_RATES_X1 with both rates gamma_p and gamma_d multiplied by RATES_SCALE (the same
# as dividing tau by it), chosen so that its largest change after one pair is +3.00 %, the STDP rules' (+2.5 ms;
# rates_scale_for_peak, discrete rule). Its rate curve keeps the paper's shape (depression at low post rates,
# zero near 12 Hz, potentiation above); at low rates it is ~1.6x the paper's, at high rates about the paper's
# (in 2 s the weights there near their bound). A lone post spike depresses by 0.55 %.
def rates_scale_for_peak(p=None, peak=0.03):
    """The factor on gamma_p and gamma_d that makes a set's largest one-pair change equal `peak` (rule as it runs)."""
    p = CALCIUM_RATES_X1 if p is None else p
    d = np.round(np.arange(0.1, 10.01, 0.1), 1)
    pre, post = rules.pair_columns(d)

    def top(s):
        q = dict(p, gamma_p=p["gamma_p"] * s, gamma_d=p["gamma_d"] * s)
        return (rules.run_calcium(q, pre, post, 1.0)["w"] - 1).max()

    lo, hi = 0.2, 10.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if top(mid) < peak else (lo, mid)
    return 0.5 * (lo + hi)


RATES_SCALE = 1.5808
CALCIUM_RATES = dict(CALCIUM_RATES_X1, gamma_p=CALCIUM_RATES_X1["gamma_p"] * RATES_SCALE,
                     gamma_d=CALCIUM_RATES_X1["gamma_d"] * RATES_SCALE)
