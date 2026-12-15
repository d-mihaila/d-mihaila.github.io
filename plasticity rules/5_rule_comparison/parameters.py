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

THE UNIVERSAL COMPARISON (the matching, 11 Dec 2026; plasticity_matching.ipynb, rule_equations.pdf)
            Every rule: All-to-All interactions (PAIRING), Bi & Poo's window time constants (tau_plus = 16.8 ms,
            tau_minus = 33.7 ms), and at its target weight w_t the same per-pair window (matched_window):
                Delta w / w_t = +STDP_P e^(-Dt / tau_plus) (Dt > 0),  -STDP_D e^(Dt / tau_minus) (Dt < 0)
            STDP_P, STDP_D = K_STDP x (the equal-area window closest to Bi & Poo's per-pair change; bp_balanced):
            10.08 % and 5.03 % at K_STDP = 10. Equal areas: w_t is every pair rule's equilibrium under uncorrelated
            firing. The triplet rule meets the window as its mean window at its cell's goal rate.
Section 1   van Rossum (2000): STDP without noise, with and without ADS x10 (K_ADS; x100 until 11 Dec 2026)
Section 2   Gütig (2003): the paper's area ratio alpha_eff = 1.05, mu solved for the equilibrium at the target
Section 3   the triplet rule of Pfister & Gerstner (2006): their tables (both data sets, All-to-All and Nearest-Spike,
            full and minimal) and the data they fitted; the runs take two All-to-All minimal fits (TRIPLET_FITS:
            hippocampal and visual cortex), A2- matched, A3+ per E cell so that its input drive does not drift at its
            own frozen rate, and a sliding threshold per E cell with tau_r set by the rate loop's stability
Appendix    Graupner & Brunel (2012): calcium, two fitted sets (part 5's third rule until 11 Dec 2026; its runs
            are done and stay in the records). calcium_fit: fitted to one pair of spikes. calcium_rates: keeps the
            paper's behaviour under rates and scales up its response to a pair (both against the window from before the matching,
            figure1_target).
Variants    the runs: {vr, vr_ads, gutig} x {w_star, w_info} and the triplet rule's two fits at w_star, in PING, COBA and
            COBA + inhibition (RUN; triplet_hip__w_info is defined but optional; + the calcium runs of the appendix)

COBA + inhibition (coba_inh, 15 Dec 2026): exp171's student. Every formula above applies to it unchanged: its own trained
X -> E weights give w*, its own frozen run (0-50 s, part 5's) gives the active cells and the ADS and triplet goals, and
the window for w_info is PING's gamma cycle, as for COBA. Its w_info is known only after that frozen run, so EXPECTED
holds None for it until it is pinned (assert_targets then checks w* only).

So every rule moves a weight at its target by the same amount per pair, with the same time course, and every pair
counts the same way; they differ only in how the window changes with the weight (van Rossum: additive potentiation,
multiplicative depression; Gütig: (1 - w)^mu and w^mu; triplet: none) and with the postsynaptic rate and spike
pattern (triplet), and in homeostasis (ADS, the triplet's sliding threshold).

Everything is computed from the trained weights and MNIST (data_io); `print_tables()` prints it all.
Only NumPy (and SciPy for the calcium fits of the appendix) is needed.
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
K_STDP = 10.0  # every STDP rule runs 10x faster than biology (Bi & Poo's per-pair change since the matching (11 Dec 2026); part 4's factor)
K_ADS = 10.0  # ADS runs 10x faster than the paper, as the STDP rules (11 Dec 2026; x100 before, part 4's choice)
EXPECTED = {  # checked by check(); recomputed from the weights and MNIST every time
    "ping": dict(w_star=0.0352523, w_info=0.00607323),
    "coba": dict(w_star=0.0239296, w_info=0.0255569),
    # w_info: None until the frozen run's goals exist on the machine that runs part 5 (then pin the printed value)
    "coba_inh": dict(w_star=0.0315797, w_info=None),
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


def assert_targets(rtol=1e-4, networks=None):
    """Stop if a recomputed target differs from EXPECTED by more than rtol (networks: all by default)."""
    for (net, t), (value, diff) in check(networks).items():
        if not np.isfinite(value) or (diff is not None and diff > rtol):
            raise RuntimeError(f"{net} {t} = {value} differs from parameters.EXPECTED ({diff})")


def check(networks=None):
    """Recompute the targets and compare them with EXPECTED (relative difference)."""
    out = {}
    for net in NETWORKS if networks is None else networks:
        for t in TARGETS:
            expected = EXPECTED[net][t]
            value = target_weight(net, t)
            out[(net, t)] = (value, None if expected is None else abs(value / expected - 1))
    return out


# ===========================================================================
# The universal comparison (the matching, 11 Dec 2026): one window, one interaction, one speed
# ===========================================================================

# Bi & Poo (2001), Annu. Rev. Neurosci. 24:139-166, Fig. 1: their 1998 data (cultured hippocampal neurons, EPSC
# change after 60 pre-post pairs at 1 Hz) fitted with Delta W = A e^(-|Dt| / tau) on each side. Van Rossum et al.
# (2000) quote the same two time constants (17 +- 9 ms, 34 +- 13 ms) and take 20 ms for both "for simplicity"; Pfister &
# Gerstner (2006) take these exact values. The raw points of Bi & Poo's 1998 Fig. 7 are not in this folder: the fit is
# the target (plasticity_matching.ipynb), with Wang et al.'s (2005) +-10 ms pairs from the same lab as a check.
BI_POO_2001 = dict(A_plus=0.777, A_minus=0.273, tau_plus_ms=16.8, tau_minus_ms=33.7, pairs=60, freq_hz=1.0)
TAU_PLUS_MS, TAU_MINUS_MS = BI_POO_2001["tau_plus_ms"], BI_POO_2001["tau_minus_ms"]  # every rule (rules.TAU_*_MS)
PAIRING = rules.PAIRING  # "all_to_all": every rule (plasticity_matching.ipynb, Figure M3)
assert (TAU_PLUS_MS, TAU_MINUS_MS) == (rules.TAU_PLUS_MS, rules.TAU_MINUS_MS)


def bp_window(dt_ms, *, total=True):
    """Bi & Poo's fitted window, relative change: after the 60 pairs (total=True, their Delta W) or per pair
    (total=False, bp_per_pair's amplitudes). dt = t_post - t_pre (ms); dt = 0 gives 0."""
    dt_ms = np.asarray(dt_ms, float)
    a_p, a_m = (BI_POO_2001["A_plus"], BI_POO_2001["A_minus"]) if total else bp_per_pair()
    return np.where(dt_ms > 0, a_p * np.exp(-dt_ms / TAU_PLUS_MS),
                    np.where(dt_ms < 0, -a_m * np.exp(dt_ms / TAU_MINUS_MS), 0.0))


BP_READING = "compound"  # how one pair's change is read from the 60 pairs' (bp_per_pair)


def bp_per_pair(reading=None):
    """Bi & Poo's per-pair change at Dt -> 0. "compound" (part 5's): the 60 pairs act independently and compound,
    (1 + a+)^60 = 1 + A+ and (1 - a-)^60 = 1 - A-: a+ = 0.963 %, a- = 0.530 % (Graupner et al. 2016 use 0.0096 and
    0.0053). "linear": the 60 pairs' change divided by 60, as van Rossum et al. (2000) read it: a+ = 1.295 %,
    a- = 0.455 %. The equal-area window closest to either is almost the same (bp_balanced: 1.008 / 0.503 % against
    1.040 / 0.518 %)."""
    n = BI_POO_2001["pairs"]
    if (reading or BP_READING) == "linear":
        return BI_POO_2001["A_plus"] / n, BI_POO_2001["A_minus"] / n
    return (1 + BI_POO_2001["A_plus"]) ** (1 / n) - 1, 1 - (1 - BI_POO_2001["A_minus"]) ** (1 / n)


def bp_balanced(reading=None):
    """The per-pair window closest to Bi & Poo's whose two lobes have equal areas, p tau_plus = d tau_minus
    (least squares on the relative error of both peaks). Equal areas: a synapse at its target weight that meets
    uncorrelated firing (All-to-All) neither grows nor shrinks, so the target is every rule's equilibrium.
    -> p = 1.008 %, d = 0.503 % per pair (Bi & Poo, compounded: 0.963 %, 0.530 %; their own areas differ by 10 %)."""
    a_p, a_m = bp_per_pair(reading)
    r = TAU_MINUS_MS / TAU_PLUS_MS
    d = (r / a_p + 1 / a_m) / ((r / a_p) ** 2 + (1 / a_m) ** 2)
    return dict(p=r * d, d=d, bp_plus=a_p, bp_minus=a_m)


BP_MATCH = bp_balanced()
STDP_P = K_STDP * BP_MATCH["p"]  # relative potentiation per pair at the target weight, Dt -> 0 (x10: 10.08 %)
STDP_D = K_STDP * BP_MATCH["d"]  # relative depression per pair at the target weight, Dt -> 0 (x10: 5.03 %)


def matched_window(dt_ms):
    """THE matched window: the relative change per pair at the target weight, +STDP_P e^(-Dt / 16.8 ms) for Dt > 0
    and -STDP_D e^(Dt / 33.7 ms) for Dt < 0 (Bi & Poo's shape, equal areas, x K_STDP). Van Rossum and Gütig meet it
    at their target weight; the triplet rule meets it as its mean window at its cell's goal rate."""
    dt_ms = np.asarray(dt_ms, float)
    return np.where(dt_ms > 0, STDP_P * np.exp(-dt_ms / TAU_PLUS_MS),
                    np.where(dt_ms < 0, -STDP_D * np.exp(dt_ms / TAU_MINUS_MS), 0.0))


# ===========================================================================
# Section 1 — van Rossum, Bi & Turrigiano (2000)
# ===========================================================================

PAPER_VR = dict(
    c_p_us=7e-6,  # 7 pS potentiation per pair
    c_d=0.003,  # relative depression per pair
    sigma=0.015,  # multiplicative noise
    tau_ms=20.0,  # both sides ("the asymmetry is not essential"; Bi & Poo: 17 and 34 ms)
    w_max_us=None,  # no upper bound
    pairing="first event after each spike (restricted)",
)
PAPER_ADS = dict(tau_rate_ms=1e5, beta=4e-5, gamma=1e-7, goal_hz=20.0)  # beta /s/Hz, gamma /s^2/Hz
VR_CAP = 4.0  # safety cap: 4 x the largest trained weight (the paper needs none)


def vanrossum(network, target):
    """van Rossum's STDP as part 5 runs it since the matching (11 Dec 2026): no noise, All-to-All, Bi & Poo's time constants, and at the
    target weight the matched window: c_d = STDP_D (relative depression, the paper's form) and c_p = STDP_P w_t
    (additive potentiation). Under uncorrelated firing it settles at c_p tau_plus / (c_d tau_minus) = w_t."""
    w_t = target_weight(network, target)
    return dict(
        c_d=STDP_D,
        c_p_us=STDP_P * w_t,
        sigma=0.0,  # no noise (part 5's choice)
        tau_plus_ms=TAU_PLUS_MS,
        tau_minus_ms=TAU_MINUS_MS,
        w_max_us=VR_CAP * w_max_trained(network),
        pairing=PAIRING,
        target=target,
        w_target_us=w_t,
    )


def ads():
    """van Rossum's ADS (Eq. 3) x K_ADS (= 10), one sensor per E cell; the goal is each cell's frozen rate."""
    return dict(
        tau_rate_ms=PAPER_ADS["tau_rate_ms"] / K_ADS,  # 100 s -> 10 s
        beta=PAPER_ADS["beta"] * K_ADS,  # x10
        gamma=PAPER_ADS["gamma"] * K_ADS**2,  # x10^2 (the integral term scales with k^2)
        apply_at=1e-4,  # float32-safe application in log steps (network_rules)
    )


# ===========================================================================
# Section 2 — Gütig, Aharonov, Rotter & Sompolinsky (2003)
# ===========================================================================

PAPER_GUTIG = dict(
    alpha=1.05,  # their main value: depression / potentiation (one time constant, so also the ratio of the areas)
    tau_ms=20.0,
    mu="0 to 1 (swept)",
    lam=1e-3,  # the linear Poisson neuron (Fig. 2A); 3e-3 for mu = 0
    w_max="1 (weights normalised to [0, 1])",
    pairing="all to all",
)


def gutig(network, target, lam_factor=1.0):
    """Gütig's rule as part 5 runs it since the matching (11 Dec 2026): All-to-All, Bi & Poo's time constants, the paper's ratio of the
    depression and potentiation AREAS alpha_eff = alpha tau_minus / tau_plus = 1.05 (so alpha = 1.05 x 16.8 / 33.7 on
    the amplitudes), mu so that his equilibrium 1 / (1 + alpha_eff^(1/mu)) is the target, and lambda so that at the
    target his depression per pair is STDP_D w_t (then his potentiation per pair there is STDP_P w_t: the matched
    window)."""
    w_t = target_weight(network, target)
    w_max = w_max_trained(network)
    w_hat = w_t / w_max
    alpha_eff = PAPER_GUTIG["alpha"]
    alpha = alpha_eff * TAU_PLUS_MS / TAU_MINUS_MS
    if not 0 < w_hat < 0.5:
        raise ValueError(f"{network} {target}: Gütig's equilibrium needs w_target / w_max < 0.5 (is {w_hat:.3f})")
    mu = math.log(alpha_eff) / math.log((1 - w_hat) / w_hat)  # 1 / (1 + alpha_eff^(1/mu)) = w_hat
    lam = STDP_D * w_t / (alpha * w_max * w_hat**mu)  # alpha lam w_max w_hat^mu = STDP_D w_target
    return dict(lam=lam * lam_factor, lam_factor=lam_factor, alpha=alpha, alpha_eff=alpha_eff, mu=mu,
                tau_plus_ms=TAU_PLUS_MS, tau_minus_ms=TAU_MINUS_MS, w_max_us=w_max, w_hat_target=w_hat,
                pairing=PAIRING, target=target, w_target_us=w_t)


# ===========================================================================
# The 11 Dec 2026 matching window (used only by the calcium appendix's fits, which are done)
# ===========================================================================


def figure1_target(dt_ms):
    """The window part 5 matched to before the matching (11 Dec 2026) (van Rossum at his target with the paper's 20 ms on both sides,
    +-c_d K(Dt), c_d = 0.003 x 10). Kept only because the calcium appendix was fitted to it; the rules now meet
    matched_window."""
    dt_ms = np.asarray(dt_ms, float)
    c_d = PAPER_VR["c_d"] * K_STDP
    k = np.exp(-np.abs(dt_ms) / PAPER_VR["tau_ms"])
    return np.where(dt_ms > 0, c_d * k, np.where(dt_ms < 0, -c_d * k, 0.0))


# ===========================================================================
# Section 3 — the triplet rule: Pfister & Gerstner (2006)
# ===========================================================================

# Pfister & Gerstner (2006), Tables 3 (visual cortex: Sjöström et al. 2001) and 4 (hippocampal culture: Wang et al.
# 2005), each fitted separately for All-to-All and Nearest-Spike interactions, full and minimal:
# (pairing, model) -> dict(A2+, A3+, A2-, A3-, tau_x, tau_y; E = their fitting error). tau_x in brackets in the paper
# (the error barely depends on it) is kept; "—" (minimal models, A3- = 0) is None. tau_plus = 16.8 ms and
# tau_minus = 33.7 ms in every row (Bi & Poo 2001). Amplitudes in relative units (the change of a weight of 1).
PG_TAU_PLUS_MS, PG_TAU_MINUS_MS = 16.8, 33.7
_PG_KEYS = ("a2_plus", "a3_plus", "a2_minus", "a3_minus", "tau_x_ms", "tau_y_ms", "E")
PG_TABLES = {
    "visual": {
        ("all_to_all", "full"): dict(zip(_PG_KEYS, (5e-10, 6.2e-3, 7e-3, 2.3e-4, 101.0, 125.0, 0.33))),
        ("all_to_all", "minimal"): dict(zip(_PG_KEYS, (0.0, 6.5e-3, 7.1e-3, 0.0, None, 114.0, 0.34))),
        ("nearest", "full"): dict(zip(_PG_KEYS, (8.8e-11, 5.3e-2, 6.6e-3, 3.1e-3, 714.0, 40.0, 0.22))),
        ("nearest", "minimal"): dict(zip(_PG_KEYS, (0.0, 5e-2, 8e-3, 0.0, None, 40.0, 0.34))),
    },
    "hippocampal": {
        ("all_to_all", "full"): dict(zip(_PG_KEYS, (6.1e-3, 6.7e-3, 1.6e-3, 1.4e-3, 946.0, 27.0, 2.9))),
        ("all_to_all", "minimal"): dict(zip(_PG_KEYS, (5.3e-3, 8e-3, 3.5e-3, 0.0, None, 40.0, 3.4))),
        ("nearest", "full"): dict(zip(_PG_KEYS, (4.6e-3, 9.1e-3, 3e-3, 7.5e-9, 575.0, 47.0, 2.9))),
        ("nearest", "minimal"): dict(zip(_PG_KEYS, (4.6e-3, 9.1e-3, 3e-3, 0.0, None, 48.0, 2.9))),
    },
}
# The data they were fitted to. Table 1 (Sjöström et al. 2001, visual cortex L5): 60 pairs at Dt = +-10 ms, repeated at
# 0.1-50 Hz; (frequency Hz, Dt ms) -> (Delta w, SEM).
SJOSTROM_2001 = {
    (0.1, 10.0): (-0.04, 0.05), (10.0, 10.0): (0.14, 0.10), (20.0, 10.0): (0.29, 0.14), (40.0, 10.0): (0.53, 0.11),
    (50.0, 10.0): (0.56, 0.26), (0.1, -10.0): (-0.29, 0.08), (10.0, -10.0): (-0.41, 0.11), (20.0, -10.0): (-0.34, 0.10),
    (40.0, -10.0): (0.56, 0.32), (50.0, -10.0): (0.75, 0.19),
}


def _pre_post_pre(d1, d2):  # 2 pre, 1 post: d1 = t_post - t_pre1 > 0, d2 = t_post - t_pre2 < 0
    return ([-d1, -d2], [0.0])


def _post_pre_post(d1, d2):  # 1 pre, 2 post: d1 = t_post1 - t_pre < 0, d2 = t_post2 - t_pre > 0
    return ([0.0], [d1, d2])


def _quadruplet(T, d=5.0):  # two pairs (5 ms), their centres T apart; T > 0: post-pre then pre-post; T < 0: the opposite
    return ([d, T], [0.0, T + d]) if T > 0 else ([0.0, -T + d], [d, -T])


# Table 2 (Wang et al. 2005, hippocampal culture): every protocol 60 times at 1 Hz; name -> ((pre ms, post ms), Delta w, SEM)
WANG_2005 = {
    "pair +10": (([0.0], [10.0]), 0.25, 0.05),
    "pair -10": (([0.0], [-10.0]), -0.17, 0.05),
    "quadruplet T = -88.5": (_quadruplet(-88.5), -0.003, 0.03),
    "quadruplet T = 83.7": (_quadruplet(83.7), 0.06, 0.04),
    "quadruplet T = 20": (_quadruplet(20.0), 0.21, 0.04),
    "pre-post-pre (5, -5)": (_pre_post_pre(5, -5), -0.01, 0.04),
    "pre-post-pre (10, -10)": (_pre_post_pre(10, -10), 0.03, 0.04),
    "pre-post-pre (15, -5)": (_pre_post_pre(15, -5), 0.01, 0.03),
    "pre-post-pre (5, -15)": (_pre_post_pre(5, -15), 0.24, 0.06),
    "post-pre-post (-5, 5)": (_post_pre_post(-5, 5), 0.33, 0.04),
    "post-pre-post (-10, 10)": (_post_pre_post(-10, 10), 0.34, 0.04),
    "post-pre-post (-5, 15)": (_post_pre_post(-5, 15), 0.22, 0.08),
    "post-pre-post (-15, 5)": (_post_pre_post(-15, 5), 0.29, 0.05),
}
# Gjorgjieva et al. (2011) use the visual-cortex All-to-All minimal row, but their text gives A3+ = 7.1e-3 and
# A2- = 6.5e-3, the other way round from Pfister & Gerstner's Table 3. Part 5 uses Pfister & Gerstner's tables.

# The two triplet rules part 5 runs since the matching (11 Dec 2026): Pfister & Gerstner's All-to-All MINIMAL fits to each data set, so
# each keeps the paper's time constants and its ratios A2+ / A2- and A3- / A2- (A3- = 0 in both). The hippocampal fit
# is to Wang et al. (2005), the same culture system (Bi's lab) as the window every rule is matched to; it potentiates
# on lone pairs (A2+ > 0, tau_y = 40 ms). The visual-cortex fit is to Sjöström et al. (2001): no potentiation from
# lone pairs (A2+ = 0), all of it from the triplet term (tau_y = 114 ms), so it depends most on the rate.
TRIPLET_FITS = {
    "hip": dict(data="hippocampal", model="minimal", label="hippocampal culture (Wang et al. 2005)"),
    "vis": dict(data="visual", model="minimal", label="visual cortex (Sjöström et al. 2001)"),
}
# The sliding threshold (Pfister & Gerstner's BCM section): s_j = (nu_bar_j / goal_j)^p on A2+ and A2-, p = 2 (their
# Fig. 7). Its sensor's time constant per cell, tau_r_j = 1 / (gain kappa_j) (triplet_tau_r): the rate loop of cell j
# is then stable as long as its rate rises less than gain-fold steeply with its input drive (plasticity_matching.ipynb,
# Figure M7); kept between tau_r_min and tau_r_max (ms).
TRIPLET_SLIDE = dict(p=2.0, gain=3.0, tau_r_min_ms=50.0, tau_r_max_ms=1e5)
TRIPLET_GOAL_FLOOR_HZ = ACTIVE_HZ  # a silent cell's goal is raised to 1 Hz (A3+ grows as 1 / goal)
TRIPLET_BALANCE = "inputs"  # A3+ per cell: "inputs" (its own inputs, as they drive it) or "mean" (one input at triplet_pre_hz)


def pg_row(pairing=None, model="minimal", data="hippocampal"):
    """One row of Pfister & Gerstner's Tables 3-4 (a dict; tau_x None for the minimal models)."""
    return dict(PG_TABLES[data][(pairing or PAIRING, model)])


def pg_config(pairing, model, data):
    """The bench form (rules.triplet_stdp) of one of Pfister & Gerstner's own fitted rules (relative units)."""
    row = pg_row(pairing, model, data)
    return rules.triplet_stdp(dict(row, tau_plus_ms=PG_TAU_PLUS_MS, tau_minus_ms=PG_TAU_MINUS_MS, pairing=pairing))


def pg_protocol_change(cfg, patterns, freq_hz, n_rep=60):
    """Delta w after each pattern (pre ms, post ms) repeated n_rep times at freq_hz, from w = 1 (the rule is additive:
    Delta w is the sum of every update), on the bench as the networks run (0.1-ms steps)."""
    pre, post = rules.pattern_trains(patterns, n_rep, freq_hz)
    return rules.run_triplet(cfg, pre, post, 1.0)["w"] - 1.0


def pg_fit(pairing, model, data):
    """Pfister & Gerstner's fitting error (their Eq. 5) of their own fitted rule, recomputed here:
    E = (1/P) sum_i ((Delta w_exp_i - Delta w_model_i) / SEM_i)^2. Returns dict(E, E_paper, names, data, sem, model)."""
    cfg = pg_config(pairing, model, data)
    if data == "visual":
        names = [k for k in SJOSTROM_2001]
        model_dw = np.empty(len(names))
        for f in sorted({k[0] for k in names}):
            idx = [i for i, k in enumerate(names) if k[0] == f]
            model_dw[idx] = pg_protocol_change(cfg, [([0.0], [names[i][1]]) for i in idx], f)
        exp_dw = np.array([SJOSTROM_2001[k][0] for k in names])
        sem = np.array([SJOSTROM_2001[k][1] for k in names])
    else:
        names = list(WANG_2005)
        model_dw = pg_protocol_change(cfg, [WANG_2005[k][0] for k in names], 1.0)
        exp_dw = np.array([WANG_2005[k][1] for k in names])
        sem = np.array([WANG_2005[k][2] for k in names])
    e = float(np.mean(((exp_dw - model_dw) / sem) ** 2))
    return dict(E=e, E_paper=pg_row(pairing, model, data)["E"], names=names, data=exp_dw, sem=sem, model=model_dw)


def triplet_pre_hz(network="ping"):
    """The rate of the input behind a typical input spike into a firing cell: the mean rate of the inputs of the existing
    synapses onto the cells that fire, each weighted by the spikes it sends them (PING 8.9 Hz, COBA 9.0 Hz; the mean
    over all 784 inputs is 3.3 Hz, but dark pixels send almost nothing)."""
    r = mean_pixel_rates()
    sent = ((trained(network) > 0)[:, active_cells(network)] * r[:, None]).sum(axis=1)  # each input's spikes into them
    return float((sent * r).sum() / sent.sum())


def triplet_a3(network, base, goals, *, balance=None):
    """A3+ per E cell, given the rule's other amplitudes and time constants (base: a rules.triplet_stdp dict): the drift
    under independent Poisson firing, with the cell at its goal and the sliding threshold's sensor there, is zero.
    balance "inputs": summed over the cell's own existing inputs (each at its mean rate r_i), each weighted by r_i, i.e.
    the cell's mean input drive sum_i w_i r_i does not drift. "mean": one input at triplet_pre_hz. With All-to-All and
    A3- = 0 (both of part 5's fits) the two are the same: the balance does not depend on the input rate. Cells
    without an input that fires get the "mean" value."""
    balance = TRIPLET_BALANCE if balance is None else balance
    goals = np.asarray(goals, float)
    plain = rules.triplet_balance(base, goals, triplet_pre_hz(network))
    if balance == "mean":
        return plain
    if balance != "inputs":
        raise ValueError(f"unknown balance {balance!r}")
    r = mean_pixel_rates()
    t = rules.triplet_rate_terms(base, r[:, None], goals[None, :])  # [784, cells] per unit amplitude
    drive = (trained(network) > 0) * r[:, None]  # each synapse weighted by its input's rate
    up3 = (drive * t["U3"]).sum(axis=0)
    rest = (drive * (base["a2_minus"] * t["D2"] + base["a3_minus"] * t["D3"] - base["a2_plus"] * t["U2"])).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        a3 = rest / up3
    return np.where(up3 > 0, a3, plain)


def triplet_goals(network):
    """Each E cell's goal rate: its rate in the frozen network's first 50 s (ADS's goals), at least 1 Hz."""
    return np.maximum(io.load_ads_goals(network).astype(np.float64), TRIPLET_GOAL_FLOOR_HZ)


def triplet_kappa(network, cfg, goals, *, rel=1e-4):
    """kappa_j (1/s): how fast cell j's input drive D_j = sum_i w_ij r_i grows under the triplet rule per unit relative
    rate error x = nu_j / goal_j - 1, at the goal with the sensor there (independent Poisson firing, the trained
    weights): d ln D_j / dt = kappa_j x for small x. With All-to-All, A3- = 0: kappa_j = goal_j (A2- tau_minus - A2+
    tau_plus) sum_i r_i^2 / sum_i w_ij r_i. The sensor enters as -p kappa_j y (y = nu_bar_j / goal_j - 1), so the loop
        dx/dt = gamma kappa (x - p y),   dy/dt = (x - y) / tau_r
    (gamma = d ln nu / d ln D, the cell's rate gain) is stable iff tau_r < 1 / (gamma kappa) (p > 1).
    cfg: a rules.triplet_stdp dict with A3+ per cell."""
    goals = np.asarray(goals, float)
    r = mean_pixel_rates()
    w = trained(network)
    drive = (w > 0) * r[:, None]

    def drift(nu):
        t = rules.triplet_rate_terms(cfg, r[:, None], nu[None, :])
        a3 = np.broadcast_to(cfg["a3_plus"], goals.shape)
        per = cfg["a2_plus"] * t["U2"] + a3[None, :] * t["U3"] - cfg["a2_minus"] * t["D2"] - cfg["a3_minus"] * t["D3"]
        return (drive * per).sum(axis=0)  # d D_j / dt (uS Hz / s)

    d_drift = (drift(goals * (1 + rel)) - drift(goals * (1 - rel))) / (2 * rel)
    d_now = (w * r[:, None]).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d_now > 0, d_drift / d_now, 0.0)


def triplet_tau_r(kappa, slide=None):
    """The sliding threshold's time constant per cell (ms): 1 / (gain kappa_j), within [tau_r_min, tau_r_max]."""
    slide = dict(TRIPLET_SLIDE, **(slide or {}))
    kappa = np.asarray(kappa, float)
    with np.errstate(divide="ignore"):
        tau = np.where(kappa > 0, 1000.0 / (slide["gain"] * kappa), np.inf)
    return np.clip(tau, slide["tau_r_min_ms"], slide["tau_r_max_ms"])


def triplet(network, target, *, kind="hip", slide=None, balance=TRIPLET_BALANCE):
    """Pfister & Gerstner's triplet rule as part 5 runs it since the matching (11 Dec 2026).

    From their All-to-All minimal fit (TRIPLET_FITS[kind]): tau_y, and the ratios A2+ / A2- and A3- / A2- (0). Every
    rule's: All-to-All, tau_plus = 16.8 ms, tau_minus = 33.7 ms (also the paper's), A2- = STDP_D w_t (the matched
    window's depression). Part 5's own: A3+ per E cell (triplet_a3), so that under independent Poisson firing with the
    cell at its goal (and the sensor there) its input drive does not drift; then its mean window at the goal rate is
    the matched window (A2+ + A3+ goal tau_y = STDP_P w_t). The sliding threshold's tau_r per cell (triplet_tau_r).
    Additive (no weight dependence); w_max is van Rossum's safety cap."""
    fit = TRIPLET_FITS[kind]
    row = pg_row(PAIRING, fit["model"], fit["data"])
    slide = dict(TRIPLET_SLIDE, **(slide or {}))
    w_t = target_weight(network, target)
    a2m = STDP_D * w_t
    a2p = a2m * row["a2_plus"] / row["a2_minus"]
    a3m = a2m * row["a3_minus"] / row["a2_minus"]
    goals = triplet_goals(network)
    base = dict(a2_plus_us=a2p, a3_plus_us=0.0, a2_minus_us=a2m, a3_minus_us=a3m, tau_plus_ms=TAU_PLUS_MS,
                tau_minus_ms=TAU_MINUS_MS, tau_x_ms=row["tau_x_ms"] or 100.0, tau_y_ms=row["tau_y_ms"], pairing=PAIRING)
    a3 = triplet_a3(network, rules.triplet_stdp(base), goals, balance=balance)
    kappa = triplet_kappa(network, rules.triplet_stdp(dict(base, a3_plus_us=a3)), goals)
    tau_r = triplet_tau_r(kappa, slide)
    return dict(
        base,
        a3_plus_us=[float(x) for x in a3],  # one per E cell
        slide_p=float(slide["p"]),
        slide_gain=float(slide["gain"]),
        tau_r_ms=[float(x) for x in tau_r],  # one per E cell
        goals_hz=[float(g) for g in goals],
        w_max_us=VR_CAP * w_max_trained(network),
        kind=kind,
        source=f"Pfister & Gerstner (2006), {fit['data']}, All-to-All, {fit['model']}",
        balance=balance,
        pre_hz=triplet_pre_hz(network),
        target=target,
        w_target_us=w_t,
    )


def triplet_config(network, target, **kwargs):
    """The bench form (rules.triplet_stdp) of the triplet rule, one column per E cell."""
    return rules.triplet_stdp(triplet(network, target, **kwargs))

# ===========================================================================
# The variants that run (run_plasticity.py) and their look in every figure
# ===========================================================================

ADS_LABEL = f"ADS ×{K_ADS:g}"
VARIANTS = {
    "frozen": dict(rule=None, label="frozen (no plasticity)"),
    "vr__w_star": dict(rule="vanrossum", target="w_star", homeostasis="none",
                       label="van Rossum, no noise, no ADS — w*"),
    "vr_ads__w_star": dict(rule="vanrossum", target="w_star", homeostasis="cell",
                           label=f"van Rossum, no noise, + {ADS_LABEL} — w*"),
    "gutig__w_star": dict(rule="gutig", target="w_star", label="Gütig — w*"),
    "triplet_hip__w_star": dict(rule="triplet", kind="hip", target="w_star",
                                label="triplet, hippocampal fit, sliding threshold — w*"),
    "triplet_vis__w_star": dict(rule="triplet", kind="vis", target="w_star",
                                label="triplet, visual-cortex fit, sliding threshold — w*"),
    "vr__w_info": dict(rule="vanrossum", target="w_info", homeostasis="none",
                       label="van Rossum, no noise, no ADS — w_info"),
    "vr_ads__w_info": dict(rule="vanrossum", target="w_info", homeostasis="cell",
                           label=f"van Rossum, no noise, + {ADS_LABEL} — w_info"),
    "gutig__w_info": dict(rule="gutig", target="w_info", label="Gütig — w_info"),
    # defined, not in RUN: the triplet rule has no weight equilibrium, so w_info only sets its step size
    "triplet_hip__w_info": dict(rule="triplet", kind="hip", target="w_info",
                                label="triplet, hippocampal fit, sliding threshold — w_info step size"),
    # appendix: the calcium rule (runs done; kept in the records)
    "calcium_fit": dict(rule="calcium", set="fit", label="calcium, fitted to one pair (appendix)"),
    "calcium_rates": dict(rule="calcium", set="rates", label="calcium, the paper's rate behaviour, pair peak 3 % (appendix)"),
    "calcium_paper": dict(rule="calcium", set="paper", label="calcium, paper's cortical set (reference only)"),
}
RUN = ("vr__w_star", "vr_ads__w_star", "gutig__w_star", "triplet_hip__w_star", "triplet_vis__w_star",
       "vr__w_info", "vr_ads__w_info", "gutig__w_info")
RUN_OPTIONAL = ("triplet_hip__w_info",)  # run with --variants triplet_hip__w_info
RUN_APPENDIX = ("calcium_fit", "calcium_rates")  # not run by default; their saved runs stay in the records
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
    elif spec["rule"] == "gutig":
        out["gutig"] = gutig(network, spec["target"])
    else:
        out["triplet"] = triplet(network, spec["target"], kind=spec["kind"])
    return out


def stdp_config(network, variant):
    """The bench form (rules.py) of a van Rossum, Gütig or triplet variant, for the two-cell bench."""
    p = variant_params(network, variant)
    if p["rule"] == "vanrossum":
        return rules.vanrossum_stdp(p["vanrossum"])
    if p["rule"] == "gutig":
        return rules.gutig_stdp(p["gutig"])
    return rules.triplet_stdp(p["triplet"])


# ===========================================================================
# Tables: paper against part 5
# ===========================================================================


def comparison_rows(network, appendix=False):
    """(rule, parameter, paper, part 5 at w*, part 5 at w_info, why) for one network (appendix=True: + calcium)."""
    vs, vi = vanrossum(network, "w_star"), vanrossum(network, "w_info")
    gs, gi = gutig(network, "w_star"), gutig(network, "w_info")
    th, ti, tv = triplet(network, "w_star", kind="hip"), triplet(network, "w_info", kind="hip"), triplet(network, "w_star", kind="vis")
    s = ads()
    f = lambda x, fmt="{:.4g}": fmt.format(x) if isinstance(x, (int, float)) else str(x)  # noqa: E731
    active = active_cells(network)
    goals = np.asarray(th["goals_hz"])
    k = f"x{K_ADS:g}"
    bp_p, bp_m = bp_per_pair()
    rows = [
        ("all rules", "window tau_plus, tau_minus (ms)", f"{TAU_PLUS_MS:g}, {TAU_MINUS_MS:g} (Bi & Poo 2001)",
         f"{TAU_PLUS_MS:g}, {TAU_MINUS_MS:g}", "same", "Bi & Poo's fit; Pfister & Gerstner's values"),
        ("all rules", "per pair at w_t: potentiation, depression", f"{100 * bp_p:.3g} %, {100 * bp_m:.3g} % (Bi & Poo)",
         f"{100 * STDP_P:.4g} %, {100 * STDP_D:.4g} %", "same",
         f"closest equal-area window to Bi & Poo ({100 * BP_MATCH['p']:.3g} %, {100 * BP_MATCH['d']:.3g} %) x {K_STDP:g}"),
        ("all rules", "interaction", "vR: restricted; Gütig, P&G: all-to-all", PAIRING.replace("_", "-"), "same",
         "every pair counts; equilibria independent of the rates (Figure M3)"),
        ("target", "w_target (uS)", "—", f(vs["w_target_us"]), f(vi["w_target_us"]),
         "w*: rate-weighted mean trained weight; w_info: the active cells' mean input in one gamma cycle just fires a cell"),
        ("van Rossum", "c_d", f(PAPER_VR["c_d"]), f(vs["c_d"]), f(vi["c_d"]), "matched depression per pair (relative)"),
        ("van Rossum", "c_p (uS)", f(PAPER_VR["c_p_us"]), f(vs["c_p_us"]), f(vi["c_p_us"]),
         "matched potentiation per pair at w_t: equilibrium c_p tau+ / (c_d tau-) = w_t"),
        ("van Rossum", "sigma", f(PAPER_VR["sigma"]), "0", "0", "no noise (part 5)"),
        ("van Rossum", "tau (ms)", f(PAPER_VR["tau_ms"]), f"{vs['tau_plus_ms']:g}, {vs['tau_minus_ms']:g}", "same", "all rules"),
        ("van Rossum", "w_max (uS)", "none", f(vs["w_max_us"]), f(vi["w_max_us"]), "safety cap 4 x largest trained weight"),
        ("van Rossum", "pairing", PAPER_VR["pairing"], vs["pairing"], vi["pairing"], "all rules (same equilibrium, his note)"),
        ("ADS", "tau_a (s)", f(PAPER_ADS["tau_rate_ms"] / 1000), f(s["tau_rate_ms"] / 1000), f(s["tau_rate_ms"] / 1000),
         f"{k} speed (K_ADS)"),
        ("ADS", "beta (/s/Hz)", f(PAPER_ADS["beta"]), f(s["beta"]), f(s["beta"]), k),
        ("ADS", "gamma (/s^2/Hz)", f(PAPER_ADS["gamma"]), f(s["gamma"]), f(s["gamma"]), f"{k}^2"),
        ("ADS", "goal (Hz)", f(PAPER_ADS["goal_hz"]), "each cell's frozen rate", "each cell's frozen rate",
         "holds every cell at its trained activity"),
        ("Gütig", "alpha_eff (area ratio)", f(PAPER_GUTIG["alpha"]), f(gs["alpha_eff"]), f(gi["alpha_eff"]), "the paper's"),
        ("Gütig", "alpha (amplitudes)", f(PAPER_GUTIG["alpha"]), f(gs["alpha"]), f(gi["alpha"]), "alpha_eff x tau+ / tau-"),
        ("Gütig", "tau (ms)", f(PAPER_GUTIG["tau_ms"]), f"{gs['tau_plus_ms']:g}, {gs['tau_minus_ms']:g}", "same", "all rules"),
        ("Gütig", "w_max (uS)", PAPER_GUTIG["w_max"], f(gs["w_max_us"]), f(gi["w_max_us"]), "largest trained weight"),
        ("Gütig", "w_target / w_max", "—", f(gs["w_hat_target"]), f(gi["w_hat_target"]), ""),
        ("Gütig", "mu", PAPER_GUTIG["mu"], f(gs["mu"]), f(gi["mu"]), "solved: equilibrium at the target"),
        ("Gütig", "lambda", f(PAPER_GUTIG["lam"]), f(gs["lam"]), f(gi["lam"]), "matched depression per pair at w_t"),
        ("Gütig", "pairing", PAPER_GUTIG["pairing"], gs["pairing"], gi["pairing"], "all rules"),
    ]
    for name, t, t_info in (("triplet (hip)", th, ti), ("triplet (vis)", tv, None)):
        fit = TRIPLET_FITS[t["kind"]]
        pr = pg_row(PAIRING, fit["model"], fit["data"])
        a3 = np.asarray(t["a3_plus_us"])
        tau_r = np.asarray(t["tau_r_ms"]) / 1000
        info = (lambda key, fmt="{:.4g}": f(t_info[key], fmt)) if t_info else (lambda key, fmt=None: "not run")
        rows += [
            (name, "source", f"P&G Table {'4' if fit['data'] == 'hippocampal' else '3'}, AA minimal", t["source"], "same", fit["label"]),
            (name, "tau_y (ms)", f(pr["tau_y_ms"]), f(t["tau_y_ms"]), "same", "paper"),
            (name, "A2- (uS)", f(pr["a2_minus"]) + " (w = 1)", f(t["a2_minus_us"]), info("a2_minus_us"),
             "matched depression per pair: STDP_D w_t"),
            (name, "A2+ (uS)", f(pr["a2_plus"]), f(t["a2_plus_us"]), info("a2_plus_us"), "A2- x the paper's A2+ / A2-"),
            (name, "A3+ / A2-, active cells median (10-90 %)", f(pr["a3_plus"] / pr["a2_minus"]),
             f"{np.median(a3[active]) / t['a2_minus_us']:.3g} ({np.percentile(a3[active], 10) / t['a2_minus_us']:.3g}-"
             f"{np.percentile(a3[active], 90) / t['a2_minus_us']:.3g})", "same ratio" if t_info else "not run",
             "per cell: no drift at its goal = matched mean window there"),
            (name, "sliding threshold p", "p > 1 (Fig. 7: 2)", f(t["slide_p"]), "same" if t_info else "not run", "paper"),
            (name, "tau_r (s), active cells median (10-90 %)", "<rate^p> over >= 10 min",
             f"{np.median(tau_r[active]):.3g} ({np.percentile(tau_r[active], 10):.3g}-{np.percentile(tau_r[active], 90):.3g})",
             f"{np.median(np.asarray(t_info['tau_r_ms'])[active]) / 1000:.3g}" if t_info else "not run",
             f"1 / ({t['slide_gain']:g} kappa_j): stable for rate gains < {t['slide_gain']:g}"),
            (name, "w_max (uS)", "none", f(t["w_max_us"]), info("w_max_us"), "as van Rossum: 4 x largest trained"),
        ]
    rows.append(("triplet", "goal (Hz), active cells median", "—", f(float(np.median(goals[active]))), "same",
                 f"each cell's frozen rate (ADS's goals), at least {TRIPLET_GOAL_FLOOR_HZ:g} Hz"))
    if appendix:
        ca = calcium(network)["params"]
        cr = calcium(network, "rates")["params"]
        pc = PAPER_CALCIUM
        for key, label in (("c_pre", "C_pre"), ("c_post", "C_post"), ("theta_d", "theta_d"), ("theta_p", "theta_p"),
                           ("tau_calcium", "tau_Ca (ms)"), ("delay_ms", "D (ms)"), ("gamma_d", "gamma_d"),
                           ("gamma_p", "gamma_p"), ("tau_weight", "tau (ms)"), ("b", "b"), ("beta", "beta (rho0 = 1 - beta)")):
            why = "kept from the paper" if key in FIXED_FROM_PAPER else "fitted (pair: Fig 5; rates: Fig 5 + Fig 6)"
            if key == "gamma_d":
                why = "pair set: tied, a lone post spike changes nothing; rates set: fitted"
            rows.append(("calcium (appendix)", label, f(pc[key]), "pair " + f(ca[key]), "rates " + f(cr[key]), why))
        rows.append(("calcium (appendix)", "noise sigma", f(pc["sigma"]), "pair 0", "rates 0", "no noise"))
    return rows


def print_tables(networks=NETWORKS, appendix=False):
    for net in networks:
        rows = comparison_rows(net, appendix)
        widths = [max(len(str(r[i])) for r in rows) for i in range(5)]
        head = ("rule", "parameter", "paper", "part 5, w*", "part 5, w_info")
        if appendix:
            head = head[:3] + ("part 5, w* (calcium: pair set)", "part 5, w_info (calcium: rates set)")
        print(f"\n{io.LABELS[net]}")
        print("  ".join(h.ljust(w) for h, w in zip(head, widths)) + "  why")
        for r in rows:
            print("  ".join(str(x).ljust(w) for x, w in zip(r[:5], widths)) + "  " + r[5])

# ===========================================================================
# Appendix — Graupner & Brunel (2012), calcium: part 5's third rule until 11 Dec 2026 (runs done)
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


# The fitted calcium set: fit_calcium(**CALCIUM_FIT_SETTINGS), 4 Dec 2026 (calibration notebook, Figure 5, until
# 11 Dec 2026); the fitted values rounded to 6 digits, then gamma_d tied exactly for the rule as it runs (dt = 0.1 ms).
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
