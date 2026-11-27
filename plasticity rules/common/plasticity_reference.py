"""Float64 NumPy references for the plasticity rules checked in this folder.

Nothing here imports snnlab, so these functions are an independent check of it.
Each class states the discrete-time convention it implements. When snnlab and a
reference disagree, the docstring tells you which convention is responsible.

Conventions shared by every class
- Time is a grid of steps of length ``dt`` (ms). Spike arrays are boolean
  ``[steps, cells]``. Step ``n`` is the time ``n * dt``.
- Weights are ``[n_pre, n_post]`` (source, target), the layout snnlab uses.
- A presynaptic spike is its arrival at the synapse, as in snnlab.
- Spikes in the same step never pair (snnlab and NEST).
- The classes keep state. Call ``run`` on consecutive chunks of one trajectory.

Units: weights in any unit (the amplitudes use the same unit), times in ms,
rates in Hz. ``dt_s`` is the step in seconds.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate, optimize
from scipy.signal import lfilter

# ---------------------------------------------------------------------------
# Spike trains
# ---------------------------------------------------------------------------


def poisson_trains(rate_hz, steps, cells, dt_ms, rng):
    """Bernoulli trains with probability ``rate * dt`` per step (snnlab's encoder).

    ``rate_hz`` may be a scalar or one rate per cell.
    """
    p = np.broadcast_to(np.asarray(rate_hz, dtype=float) * dt_ms / 1000.0, (cells,))
    if np.any(p > 1):
        raise ValueError("rate * dt exceeds one spike per step")
    return rng.random((steps, cells)) < p[None, :]


def correlated_trains(rate_hz, c, steps, cells, dt_ms, rng):
    """Bernoulli trains with pairwise correlation coefficient c (Gütig et al. 2003, Eq. 11).

    Every cell is conditioned on one shared reference train X0 of the same rate:
    P(spike | X0 = 1) = r dt + sqrt(c) (1 - r dt), P(spike | X0 = 0) = r dt (1 - sqrt(c)).
    Each cell keeps rate r; any two cells have correlation c at zero lag. c = 0
    gives independent trains.
    """
    p = rate_hz * dt_ms / 1000.0
    if c <= 0:
        return rng.random((steps, cells)) < p
    reference = rng.random(steps) < p
    on = p + math.sqrt(c) * (1 - p)
    off = p * (1 - math.sqrt(c))
    prob = np.where(reference[:, None], on, off)
    return rng.random((steps, cells)) < prob


def gamma_volleys(
    n_cells, *, cycle_hz, p_fire, jitter_ms, duration_ms, dt_ms, rng, cycle_cv=0.1
):
    """Spike steps of a population that fires in gamma volleys (a PING I population).

    Cycles follow each other with mean period 1000/cycle_hz and a coefficient of
    variation cycle_cv. In each cycle every cell fires once with probability
    p_fire, at the cycle time plus Gaussian jitter. Returns (steps, cells,
    cycle_times_ms) for the whole duration; use ``volley_chunk`` to cut chunks.
    """
    period = 1000.0 / cycle_hz
    n_cycles = int(duration_ms / period * 1.5) + 10
    cycle_times = np.cumsum(
        period * np.clip(1 + cycle_cv * rng.standard_normal(n_cycles), 0.3, None)
    )
    cycle_times = cycle_times[cycle_times < duration_ms]
    fires = rng.random((cycle_times.size, n_cells)) < p_fire
    times = cycle_times[:, None] + jitter_ms * rng.standard_normal(fires.shape)
    cycle_index, cells = np.nonzero(fires)
    t = times[cycle_index, cells]
    keep = (t >= 0) & (t < duration_ms)
    steps = np.floor(t[keep] / dt_ms).astype(np.int64)
    order = np.argsort(steps, kind="stable")
    return steps[order], cells[keep][order], cycle_times


def volley_chunk(steps, cells, start_step, n_steps, n_cells):
    """Dense boolean [n_steps, n_cells] chunk of ``gamma_volleys`` output."""
    lo, hi = np.searchsorted(steps, [start_step, start_step + n_steps])
    dense = np.zeros((n_steps, n_cells), dtype=bool)
    dense[steps[lo:hi] - start_step, cells[lo:hi]] = True
    return dense


def chunk_rng(seed, chunk):
    """An independent, reproducible generator for one chunk of one stream."""
    return np.random.default_rng([int(seed), int(chunk)])


def events_to_dense(rows, steps, cells, start_step=0):
    """snnlab ``spike_events`` rows (step, batch, cell) to a boolean array."""
    dense = np.zeros((steps, cells), dtype=bool)
    rows = np.asarray(rows)
    if rows.size:
        dense[rows[:, 0] - start_step, rows[:, 2]] = True
    return dense


# ---------------------------------------------------------------------------
# Weight dependence (Gütig et al. 2003, Eq. 2; NEST stdp_synapse)
# ---------------------------------------------------------------------------


def weight_factors(w, w_min, w_max, mu_plus, mu_minus):
    """f+ = (1 - ŵ)^mu_plus and f- = ŵ^mu_minus, with ŵ = (w - w_min)/(w_max - w_min).

    The asymmetry alpha of Gütig et al. lives in the amplitudes:
    a_plus = lambda * span, a_minus = alpha * lambda * span. numpy gives 0**0 = 1,
    so mu = 0 is the additive rule.
    """
    span = w_max - w_min
    up = np.clip((w_max - w) / span, 0.0, 1.0) ** mu_plus
    down = np.clip((w - w_min) / span, 0.0, 1.0) ** mu_minus
    return up, down


# ---------------------------------------------------------------------------
# All-to-all trace rule (snnlab PairSTDP / NonlinearSTDP; NEST stdp_synapse)
# ---------------------------------------------------------------------------


class TraceSTDP:
    """All-to-all pair STDP with power-law weight dependence.

    Each step n, in this order:
      1. traces decay: x_old = x * exp(-dt/tau_plus), y_old = y * exp(-dt/tau_minus)
      2. potentiation at post spikes:  +a_plus  * f+(w) * x_old   (pre trace)
         depression at pre arrivals:   -a_minus * f-(w) * y_old   (post trace)
      3. clip to [w_min, w_max]
      4. traces jump: x = x_old + pre, y = y_old + post (all-to-all: +1 per spike)

    Because step 2 reads the traces before step 4, same-step pairs do not pair.

    order="simultaneous" computes both terms from the start-of-step weight, as
    snnlab's ``plasticity_rules._pair`` does. order="sequential" applies
    potentiation first and then depression with the updated weight, as NEST's
    stdp_synapse does at a presynaptic spike. The two differ only in steps that
    contain both a pre arrival and a post spike, by O(a_plus * a_minus).

    noise_sigma > 0 adds van Rossum's multiplicative noise to every event:
    potentiation (a_plus f+ + nu w) x_old, depression (-a_minus f- + nu w) y_old,
    nu ~ N(0, sigma^2) per synapse and event. snnlab's built-in rules have no noise.
    """

    def __init__(
        self,
        w0,
        *,
        a_plus,
        a_minus,
        tau_plus,
        tau_minus,
        w_min,
        w_max,
        mu_plus=0.0,
        mu_minus=0.0,
        dt,
        order="simultaneous",
        noise_sigma=0.0,
        rng=None,
    ):
        if order not in {"simultaneous", "sequential"}:
            raise ValueError("order must be simultaneous or sequential")
        if noise_sigma > 0 and rng is None:
            raise ValueError("noise needs an rng")
        self.w = np.array(w0, dtype=np.float64, copy=True)
        self.a_plus, self.a_minus = float(a_plus), float(a_minus)
        self.w_min, self.w_max = float(w_min), float(w_max)
        self.mu_plus, self.mu_minus = float(mu_plus), float(mu_minus)
        self.qp = math.exp(-dt / tau_plus)
        self.qm = math.exp(-dt / tau_minus)
        self.order, self.sigma, self.rng = order, float(noise_sigma), rng
        self.x = np.zeros(self.w.shape[0])
        self.y = np.zeros(self.w.shape[1])
        self.steps = 0
        self.coincident_steps = 0  # steps with both a pre arrival and a post spike

    def _noise(self, shape, w):
        if self.sigma == 0:
            return 0.0
        return self.sigma * self.rng.standard_normal(shape) * w

    def _potentiate(self, w, so, x_old):
        up, _ = weight_factors(
            w[:, so], self.w_min, self.w_max, self.mu_plus, self.mu_minus
        )
        term = self.a_plus * up + self._noise(up.shape, w[:, so])
        return term * x_old[:, None]

    def _depress(self, w, sp, y_old):
        _, down = weight_factors(
            w[sp, :], self.w_min, self.w_max, self.mu_plus, self.mu_minus
        )
        term = -self.a_minus * down + self._noise(down.shape, w[sp, :])
        return term * y_old[None, :]

    def run(self, pre, post):
        """Advance over one chunk; returns a copy of the weights at its end."""
        pre = np.asarray(pre, dtype=bool)
        post = np.asarray(post, dtype=bool)
        steps = pre.shape[0]
        active = np.flatnonzero(pre.any(axis=1) | post.any(axis=1))
        last = -1
        for n in active:
            gap = n - last
            x_old = self.x * self.qp**gap
            y_old = self.y * self.qm**gap
            sp, so = pre[n], post[n]
            if sp.any() and so.any():
                self.coincident_steps += 1
            w = self.w
            if self.order == "simultaneous":
                delta = np.zeros_like(w)
                if so.any():
                    delta[:, so] += self._potentiate(w, so, x_old)
                if sp.any():
                    delta[sp, :] += self._depress(w, sp, y_old)
                self.w = np.clip(w + delta, self.w_min, self.w_max)
            else:
                if so.any():
                    w[:, so] = np.clip(
                        w[:, so] + self._potentiate(w, so, x_old),
                        self.w_min,
                        self.w_max,
                    )
                if sp.any():
                    w[sp, :] = np.clip(
                        w[sp, :] + self._depress(w, sp, y_old),
                        self.w_min,
                        self.w_max,
                    )
            self.x = x_old + sp
            self.y = y_old + so
            last = n
        tail = steps - 1 - last
        self.x = self.x * self.qp**tail
        self.y = self.y * self.qm**tail
        self.steps += steps
        return self.w.copy()


# ---------------------------------------------------------------------------
# Restricted nearest-spike rule (van Rossum et al. 2000; NEST stdp_nn_restr_synapse)
# ---------------------------------------------------------------------------


class RestrictedSTDP:
    """Restricted symmetric nearest-spike pairing (Morrison et al. 2008, Fig. 7C).

    - Depression at a pre arrival pairs it with the latest earlier post spike,
      but only if that post spike is not earlier than the previous pre arrival.
      In words: only the first synaptic event after a post spike depresses.
    - Potentiation at a post spike pairs it with the latest earlier pre arrival,
      but only if that arrival is not earlier than the previous post spike.
      In words: only the first post spike after a synaptic event potentiates.
    - Same-step pairs are discarded; the spike pairs with the latest spike of the
      other neuron strictly before it (NEST's documented behaviour).

    This is van Rossum et al.'s scheme ("only the first synaptic event after a
    given spike depresses ... potentiation analogously") and NEST's
    stdp_nn_restr_synapse. The weight dependence and noise are as in TraceSTDP:
    potentiation (a_plus f+ + nu w) e^{-dt_pair/tau_plus}, depression
    (-a_minus f- + nu w) e^{-dt_pair/tau_minus}.

    For van Rossum: a_plus = c_p, mu_plus = 0, a_minus = c_d * (w_max - w_min),
    mu_minus = 1, w_min = 0 and w_max far above every weight (the paper has no
    upper bound).

    order as in TraceSTDP. snnlab's built-in rules do not offer this pairing.
    """

    def __init__(
        self,
        w0,
        *,
        a_plus,
        a_minus,
        tau_plus,
        tau_minus,
        w_min,
        w_max,
        mu_plus=0.0,
        mu_minus=1.0,
        dt,
        order="simultaneous",
        noise_sigma=0.0,
        rng=None,
    ):
        if order not in {"simultaneous", "sequential"}:
            raise ValueError("order must be simultaneous or sequential")
        if noise_sigma > 0 and rng is None:
            raise ValueError("noise needs an rng")
        self.w = np.array(w0, dtype=np.float64, copy=True)
        self.a_plus, self.a_minus = float(a_plus), float(a_minus)
        self.tau_plus, self.tau_minus = float(tau_plus), float(tau_minus)
        self.w_min, self.w_max = float(w_min), float(w_max)
        self.mu_plus, self.mu_minus = float(mu_plus), float(mu_minus)
        self.dt = float(dt)
        self.order, self.sigma, self.rng = order, float(noise_sigma), rng
        self.last_pre = np.full(self.w.shape[0], -np.inf)
        self.last_post = np.full(self.w.shape[1], -np.inf)
        self.steps = 0
        self.potentiation_events = 0
        self.depression_events = 0

    def _noise(self, shape, w):
        if self.sigma == 0:
            return 0.0
        return self.sigma * self.rng.standard_normal(shape) * w

    def _potentiate(self, w, cols, age_pre, age_post):
        valid = np.isfinite(age_pre)[:, None] & (
            age_pre[:, None] <= age_post[None, cols]
        )
        kernel = np.exp(-age_pre * self.dt / self.tau_plus)[:, None]
        up, _ = weight_factors(
            w[:, cols], self.w_min, self.w_max, self.mu_plus, self.mu_minus
        )
        term = self.a_plus * up + self._noise(up.shape, w[:, cols])
        self.potentiation_events += int(valid.sum())
        return np.where(valid, kernel * term, 0.0)

    def _depress(self, w, rows, age_pre, age_post):
        valid = np.isfinite(age_post)[None, :] & (
            age_post[None, :] <= age_pre[rows, None]
        )
        kernel = np.exp(-age_post * self.dt / self.tau_minus)[None, :]
        _, down = weight_factors(
            w[rows, :], self.w_min, self.w_max, self.mu_plus, self.mu_minus
        )
        term = -self.a_minus * down + self._noise(down.shape, w[rows, :])
        self.depression_events += int(valid.sum())
        return np.where(valid, kernel * term, 0.0)

    def run(self, pre, post):
        """Advance over one chunk; returns a copy of the weights at its end."""
        pre = np.asarray(pre, dtype=bool)
        post = np.asarray(post, dtype=bool)
        active = np.flatnonzero(pre.any(axis=1) | post.any(axis=1))
        for n in active:
            now = self.steps + n
            # Ages count steps since the latest spike strictly before this step.
            age_pre = now - self.last_pre
            age_post = now - self.last_post
            cols = np.flatnonzero(post[n])
            rows = np.flatnonzero(pre[n])
            w = self.w
            if self.order == "simultaneous":
                delta = np.zeros_like(w)
                if cols.size:
                    delta[:, cols] += self._potentiate(w, cols, age_pre, age_post)
                if rows.size:
                    delta[rows, :] += self._depress(w, rows, age_pre, age_post)
                self.w = np.clip(w + delta, self.w_min, self.w_max)
            else:
                if cols.size:
                    w[:, cols] = np.clip(
                        w[:, cols] + self._potentiate(w, cols, age_pre, age_post),
                        self.w_min,
                        self.w_max,
                    )
                if rows.size:
                    w[rows, :] = np.clip(
                        w[rows, :] + self._depress(w, rows, age_pre, age_post),
                        self.w_min,
                        self.w_max,
                    )
            self.last_pre[rows] = now
            self.last_post[cols] = now
        self.steps += pre.shape[0]
        return self.w.copy()


# ---------------------------------------------------------------------------
# Synaptic scaling with proportional-integral control (van Rossum et al. 2000, Eq. 3)
# ---------------------------------------------------------------------------


class ScalingReference:
    """snnlab's SynapticScaling discretisation, computed in float64.

    Per postsynaptic neuron i and step n (``plasticity_rules.scaling_step``):
      a_i  <- a_i * exp(-dt/tau_rate) + post_i * 1000/tau_rate     (Hz)
      e_i   = a_goal - a_i
      I_i  <- I_i + dt_s * e_i                                     (Hz s)
      w_ji <- w_ji * (1 + dt_s * (beta * e_i + gamma * I_i))
    with a_i(0) = a_goal and I_i(0) = 0, as in snnlab. ``target_rate`` may be one
    goal or one goal per cell. For a population sensor, pass the population mean
    of the spikes as a single "cell" (``post.mean(axis=1, keepdims=True)``).

    The factor is common to all inputs of a neuron, so weight ratios are
    preserved exactly. The product of factors is accumulated in log space, so
    this reference has no rounding problem even at the paper's tiny gains.
    The clip to [w_min, w_max] is not applied; ``bounds_hit`` reports whether
    snnlab's clip would have acted.
    """

    def __init__(self, w0, *, target_rate, tau_rate, beta, gamma, dt, w_min, w_max):
        self.w = np.array(w0, dtype=np.float64, copy=True)
        n_post = self.w.shape[1]
        # One goal for every cell (a number) or one goal per cell (a vector).
        self.target = np.broadcast_to(
            np.asarray(target_rate, dtype=np.float64), (n_post,)
        ).copy()
        self.tau = float(tau_rate)
        self.beta, self.gamma = float(beta), float(gamma)
        self.dt = float(dt)
        self.q = math.exp(-dt / tau_rate)
        self.rate = self.target.copy()
        self.integral = np.zeros(n_post)
        self.w_min, self.w_max = float(w_min), float(w_max)
        self.bounds_hit = False

    def run(self, post, return_series=False):
        """Advance over one chunk of post spikes ``[steps, n_post]``."""
        post = np.asarray(post, dtype=float)
        dt_s = self.dt / 1000.0
        drive = post * (1000.0 / self.tau)
        rate, _ = lfilter(
            [1.0], [1.0, -self.q], drive, axis=0, zi=(self.q * self.rate)[None, :]
        )
        error = self.target - rate
        integral = self.integral + np.cumsum(error, axis=0) * dt_s
        factor = 1.0 + dt_s * (self.beta * error + self.gamma * integral)
        if np.any(factor <= 0):
            raise ValueError("scaling factor became non-positive; gains too large")
        log_gain = np.cumsum(np.log(factor), axis=0)
        self.w = self.w * np.exp(log_gain[-1])[None, :]
        self.rate, self.integral = rate[-1].copy(), integral[-1].copy()
        if np.any(self.w < self.w_min) or np.any(self.w > self.w_max):
            self.bounds_hit = True
        if return_series:
            return self.w.copy(), dict(
                rate=rate, error=error, integral=integral, log_gain=log_gain
            )
        return self.w.copy()


# ---------------------------------------------------------------------------
# Mean-field theory for imposed, independent Poisson (Bernoulli) trains
# ---------------------------------------------------------------------------


def trace_moments(rate_hz, dt_ms, tau_ms):
    """Mean and second moment of a trace read just before its jump.

    x_old(n) = sum_{k>=1} s(n-k) q^k with Bernoulli s of probability p and
    q = exp(-dt/tau). Mean p q/(1-q); variance p(1-p) q^2/(1-q^2).
    For dt -> 0 the mean tends to rate * tau.
    """
    p = rate_hz * dt_ms / 1000.0
    q = math.exp(-dt_ms / tau_ms)
    mean = p * q / (1.0 - q)
    second = p * (1.0 - p) * q**2 / (1.0 - q**2) + mean**2
    return mean, second


def all_to_all_drift_diffusion(
    w,
    *,
    a_plus,
    a_minus,
    tau_plus,
    tau_minus,
    w_min,
    w_max,
    mu_plus,
    mu_minus,
    rate_pre,
    rate_post,
    dt,
    noise_sigma=0.0,
):
    """Drift A(w) and diffusion B(w), per second, of TraceSTDP with imposed trains.

    Pre and post are independent Bernoulli trains (no neuron, no causal pairs).
    A = [p_post a+ f+ <x> - p_pre a- f- <y>] / dt_s
    B = [p_post (a+^2 f+^2 + s^2 w^2) <x^2> + p_pre (a-^2 f-^2 + s^2 w^2) <y^2>] / dt_s
    """
    w = np.asarray(w, dtype=float)
    dt_s = dt / 1000.0
    p_pre, p_post = rate_pre * dt / 1000.0, rate_post * dt / 1000.0
    x1, x2 = trace_moments(rate_pre, dt, tau_plus)
    y1, y2 = trace_moments(rate_post, dt, tau_minus)
    up, down = weight_factors(w, w_min, w_max, mu_plus, mu_minus)
    s2w2 = noise_sigma**2 * w**2
    drift = (p_post * a_plus * up * x1 - p_pre * a_minus * down * y1) / dt_s
    diffusion = (
        p_post * ((a_plus * up) ** 2 + s2w2) * x2
        + p_pre * ((a_minus * down) ** 2 + s2w2) * y2
    ) / dt_s
    return drift, diffusion


def restricted_event_moments(rate_pre, rate_post, dt_ms, tau_ms):
    """Expected kernel e^{-lag/tau} and its square, per step, for RestrictedSTDP.

    For independent Bernoulli trains, a potentiation event at lag k steps needs:
    a post spike now, a pre spike k steps ago, and neither spike in between.
    Its probability is p_pre p_post s^(k-1), s = (1-p_pre)(1-p_post). Summing the
    kernel q^k gives p_pre p_post q/(1-qs); the square gives p_pre p_post q^2/(1-q^2 s).
    Depression events have the same moments.
    """
    p_pre, p_post = rate_pre * dt_ms / 1000.0, rate_post * dt_ms / 1000.0
    s = (1 - p_pre) * (1 - p_post)
    q = math.exp(-dt_ms / tau_ms)
    first = p_pre * p_post * q / (1 - q * s)
    second = p_pre * p_post * q**2 / (1 - q**2 * s)
    return first, second


def restricted_drift_diffusion(
    w,
    *,
    a_plus,
    a_minus,
    tau_plus,
    tau_minus,
    w_min,
    w_max,
    mu_plus,
    mu_minus,
    rate_pre,
    rate_post,
    dt,
    noise_sigma=0.0,
):
    """Drift and diffusion, per second, of RestrictedSTDP with imposed trains."""
    w = np.asarray(w, dtype=float)
    dt_s = dt / 1000.0
    m1p, m2p = restricted_event_moments(rate_pre, rate_post, dt, tau_plus)
    m1m, m2m = restricted_event_moments(rate_pre, rate_post, dt, tau_minus)
    up, down = weight_factors(w, w_min, w_max, mu_plus, mu_minus)
    s2w2 = noise_sigma**2 * w**2
    drift = (m1p * a_plus * up - m1m * a_minus * down) / dt_s
    diffusion = (
        m2p * ((a_plus * up) ** 2 + s2w2) + m2m * ((a_minus * down) ** 2 + s2w2)
    ) / dt_s
    return drift, diffusion


def fokker_planck_stationary(grid, drift, diffusion):
    """Stationary density P ∝ exp(∫ 2A/B dw) / B on ``grid`` (zero-flux solution).

    Valid when single jumps are small compared with the width of P.
    """
    grid = np.asarray(grid, dtype=float)
    ratio = 2.0 * np.asarray(drift) / np.asarray(diffusion)
    potential = integrate.cumulative_trapezoid(ratio, grid, initial=0.0)
    log_p = potential - np.log(diffusion)
    log_p -= log_p.max()
    density = np.exp(log_p)
    return density / integrate.trapezoid(density, grid)


def mean_field_trajectory(drift_fn, w0, t_s):
    """Integrate dw/dt = A(w) from w0 (deterministic mean-field trajectory)."""
    solution = integrate.solve_ivp(
        lambda _t, y: drift_fn(y),
        (t_s[0], t_s[-1]),
        [float(w0)],
        t_eval=t_s,
        rtol=1e-8,
        atol=1e-12,
    )
    return solution.y[0]


# ---------------------------------------------------------------------------
# Closed forms from the papers
# ---------------------------------------------------------------------------


def gutig_fixed_point(alpha, mu_plus, mu_minus, *, c0=0.0, window_ratio=1.0):
    """Homogeneous fixed point ŵ* of Gütig et al. (2003) Eq. 15, two exponents.

    Solves (1 - ŵ)^mu_plus (1 + c0) * window_ratio = alpha * ŵ^mu_minus, where
    window_ratio = T+/T- is the ratio of the two window integrals (1 for equal
    time constants) and c0 the mean effective causal correlation (0 for imposed,
    independent trains; 1/(tau r N) for the linear Poisson neuron).
    Returns nan when there is no interior root (the additive rule).
    """
    gain = (1.0 + c0) * window_ratio

    def balance(w):
        return gain * (1 - w) ** mu_plus - alpha * w**mu_minus

    lo, hi = 1e-12, 1 - 1e-12
    if np.sign(balance(lo)) == np.sign(balance(hi)):
        return float("nan")
    return optimize.brentq(balance, lo, hi, xtol=1e-14)


def gutig_eq19(alpha, mu, tau_r_n):
    """Gütig et al. (2003) Eq. 19: ŵ* for uncorrelated input to the linear neuron."""
    return 1.0 / (
        1.0 + alpha ** (1.0 / mu) * (1.0 - 1.0 / (1.0 + tau_r_n)) ** (1.0 / mu)
    )


def vanrossum_eq14(grid, *, c_p, c_d, sigma, w_tot=np.inf):
    """van Rossum et al. (2000) Eq. 14, normalised on ``grid``.

    P(w) ∝ exp(sqrt2 atan(sqrt2 sigma w / c_p) / sigma)
           / (2 sigma^2 w^2 + c_p^2)^((2 sigma^2 - c_p/W_tot + c_d) / (2 sigma^2)).
    Square-window approximation with large sigma and W_tot. Needs sigma > 0.
    """
    grid = np.asarray(grid, dtype=float)
    corr = 0.0 if np.isinf(w_tot) else c_p / w_tot
    exponent = (2 * sigma**2 - corr + c_d) / (2 * sigma**2)
    log_p = math.sqrt(2) * np.arctan(
        math.sqrt(2) * sigma * grid / c_p
    ) / sigma - exponent * np.log(2 * sigma**2 * grid**2 + c_p**2)
    log_p -= log_p.max()
    density = np.exp(log_p)
    return density / integrate.trapezoid(density, grid)


def vanrossum_appendix_density(grid, *, c_p, c_d, sigma, w_tot=np.inf):
    """Numerical stationary solution of van Rossum et al. (2000) Eqs. 11-13.

    A(w) = p_d [-c_d w + (1 + w/W_tot) c_p]
    B(w) = p_d [c_d^2 w^2 + (1 + w/W_tot) c_p^2 + (2 + w/W_tot) w^2 sigma^2]
    The common factor p_d cancels. This is the density the paper solved
    numerically; Eq. 14 is its large-sigma, large-W_tot closed form. sigma = 0
    is allowed (the deterministic rule).
    """
    grid = np.asarray(grid, dtype=float)
    inv = 0.0 if np.isinf(w_tot) else 1.0 / w_tot
    drift = -c_d * grid + (1 + grid * inv) * c_p
    diffusion = (
        c_d**2 * grid**2
        + (1 + grid * inv) * c_p**2
        + (2 + grid * inv) * grid**2 * sigma**2
    )
    return fokker_planck_stationary(grid, drift, diffusion)


def vanrossum_peak(*, c_p, c_d, sigma, w_tot=np.inf):
    """Peak of Eq. 14: c_p / (c_d - c_p/W_tot + 2 sigma^2)."""
    corr = 0.0 if np.isinf(w_tot) else c_p / w_tot
    return c_p / (c_d - corr + 2 * sigma**2)


def vanrossum_w_tot_from_mean(mean_w, *, c_p, c_d):
    """Invert <w> = c_p / (c_d - c_p/W_tot) for the competition parameter W_tot."""
    corr = c_d - c_p / mean_w
    return np.inf if corr <= 0 else c_p / corr


# ---------------------------------------------------------------------------
# Distribution summaries
# ---------------------------------------------------------------------------


def summary(values):
    """Mean, SD, CV and skewness of a sample (population moments)."""
    v = np.asarray(values, dtype=float).ravel()
    mean, sd = v.mean(), v.std()
    skew = np.mean(((v - mean) / sd) ** 3) if sd > 0 else 0.0
    return dict(mean=mean, sd=sd, cv=sd / mean if mean else np.nan, skew=skew)


def density_summary(grid, density):
    """Mean, SD, CV and skewness of a density on a grid."""
    mean = integrate.trapezoid(grid * density, grid)
    var = integrate.trapezoid((grid - mean) ** 2 * density, grid)
    sd = math.sqrt(var)
    skew = integrate.trapezoid(((grid - mean) / sd) ** 3 * density, grid)
    return dict(mean=mean, sd=sd, cv=sd / mean, skew=skew)


# ---------------------------------------------------------------------------
# Activity measures used by the neuron and network notebooks
# ---------------------------------------------------------------------------


def bimodality_coefficient(values):
    """(skew^2 + 1) / kurtosis; above 5/9 = 0.555 suggests two modes (uniform = 5/9)."""
    v = np.asarray(values, dtype=float).ravel()
    z = (v - v.mean()) / v.std()
    return (np.mean(z**3) ** 2 + 1) / np.mean(z**4)


def isi_cv(spike_steps_per_cell):
    """Mean coefficient of variation of the interspike intervals over cells."""
    cvs = []
    for steps in spike_steps_per_cell:
        isi = np.diff(np.sort(np.asarray(steps)))
        if isi.size >= 3:
            cvs.append(isi.std() / isi.mean())
    return float(np.mean(cvs)) if cvs else float("nan")


def population_spectrum(spikes, dt_ms, *, bin_ms=1.0, segment_s=1.0):
    """Welch spectrum of the population rate (spikes [steps, cells] -> Hz, power)."""
    from scipy.signal import welch

    bin_steps = max(1, int(round(bin_ms / dt_ms)))
    n_bins = spikes.shape[0] // bin_steps
    rate = spikes[: n_bins * bin_steps].reshape(n_bins, bin_steps, -1).sum(axis=(1, 2))
    fs = 1000.0 / (bin_steps * dt_ms)
    nperseg = min(n_bins, int(round(segment_s * fs)))
    return welch(rate - rate.mean(), fs=fs, nperseg=nperseg)


def vector_strength(spike_times_ms, cycle_times_ms):
    """Phase locking of spikes to cycles (1 = always at the same phase, 0 = none)."""
    spikes = np.asarray(spike_times_ms, dtype=float)
    cycles = np.asarray(cycle_times_ms, dtype=float)
    index = np.searchsorted(cycles, spikes) - 1
    ok = (index >= 0) & (index < cycles.size - 1)
    if not ok.any():
        return float("nan")
    start, stop = cycles[index[ok]], cycles[index[ok] + 1]
    phase = 2 * np.pi * (spikes[ok] - start) / (stop - start)
    return float(np.abs(np.mean(np.exp(1j * phase))))


# ---------------------------------------------------------------------------
# Graupner & Brunel (2012): the calcium rule
# ---------------------------------------------------------------------------

# The "DP" parameter set of Graupner & Brunel (2012), Fig. 2C (their Table S1),
# which are also snnlab's CalciumPlasticity defaults. sigma, D, beta and b are
# not part of snnlab's rule: sigma is the noise snnlab leaves out, D the
# presynaptic calcium delay (snnlab: the projection's transmission delay), and
# beta, b only enter the analysis (initial DOWN fraction, UP/DOWN weight ratio).
GB_DP = dict(
    tau_calcium=20.0,  # ms
    tau_weight=150000.0,  # ms
    c_pre=1.0,
    c_post=2.0,
    theta_d=1.0,
    theta_p=1.3,
    gamma_d=200.0,
    gamma_p=321.808,
    rho_star=0.5,
)
GB_EXTRA = dict(sigma=2.8284, delay_ms=13.7, beta=0.5, b=5.0)


def _gb_set(
    tau_ca,
    c_pre,
    c_post,
    theta_d,
    theta_p,
    gamma_d,
    gamma_p,
    sigma,
    tau_s,
    delay,
    beta,
    b,
):
    """One parameter set in the units used here (ms) plus the analysis constants."""
    return dict(
        tau_calcium=tau_ca,
        tau_weight=tau_s * 1000.0,
        c_pre=c_pre,
        c_post=c_post,
        theta_d=theta_d,
        theta_p=theta_p,
        gamma_d=gamma_d,
        gamma_p=gamma_p,
        rho_star=0.5,
        sigma=sigma,
        delay_ms=delay,
        beta=beta,
        b=b,
    )


# Graupner & Brunel (2012) SI, Table S1: the six example sets of Fig. 2C,D.
# Chosen by the authors to show the curve shapes (not fitted to data).
GB_TABLE_S1 = {
    "DP": _gb_set(20, 1.0, 2.0, 1, 1.3, 200, 321.808, 2.8284, 150, 13.7, 0.5, 5),
    "DPD": _gb_set(20, 0.9, 0.9, 1, 1.3, 250, 550, 2.8284, 150, 4.6, 0.5, 5),
    "DPD'": _gb_set(20, 1.0, 2.0, 1, 2.5, 50, 600, 2.8284, 150, 2.2, 0.5, 5),
    "P": _gb_set(20, 2.0, 2.0, 1, 1.3, 160, 257.447, 2.8284, 150, 0.0, 0.5, 5),
    "D": _gb_set(20, 0.6, 0.6, 1, 1.3, 500, 550, 5.6568, 150, 0.0, 0.5, 5),
    "D'": _gb_set(20, 1.0, 2.0, 1, 3.5, 60, 600, 2.8284, 150, 0.0, 0.5, 5),
}
# SI, Table S2: sets fitted to experimental data.
GB_TABLE_S2 = {
    # Wittenberg & Wang (2006), Fig. 3
    "hippocampal_slices": _gb_set(
        48.8373,
        1.0,
        0.275865,
        1,
        1.3,
        313.0965,
        1645.59,
        9.1844,
        688.355,
        18.8008,
        0.7,
        5.28145,
    ),
    # Wang et al. (2005), Fig. S3
    "hippocampal_cultures": _gb_set(
        11.9536,
        0.58156,
        1.76444,
        1,
        1.3,
        61.141,
        113.6545,
        2.5654,
        33.7596,
        10.0,
        0.5,
        36.0263,
    ),
    # Sjöström et al. (2001), Fig. 4, 5, S4
    "cortical_slices": _gb_set(
        22.6936,
        0.5617539,
        1.23964,
        1,
        1.3,
        331.909,
        725.085,
        3.3501,
        346.3615,
        4.6098,
        0.5,
        5.40988,
    ),
}
# The keys CalciumReference, the gb_* functions and calcium_rule.py take.
RULE_KEYS = tuple(GB_DP)
# snnlab's CalciumPlasticity spells four of them out in full.
SNNLAB_CALCIUM_NAMES = dict(
    theta_d="theta_depression",
    theta_p="theta_potentiation",
    gamma_d="gamma_depression",
    gamma_p="gamma_potentiation",
)


def gb_rule_params(params):
    """The rule's own parameters of a set (no sigma, delay, beta, b)."""
    return {k: params[k] for k in RULE_KEYS}


def gb_snnlab_params(params):
    """The same parameters under snnlab CalciumPlasticity's names (times still in ms)."""
    return {SNNLAB_CALCIUM_NAMES.get(k, k): v for k, v in gb_rule_params(params).items()}


class CalciumReference:
    """snnlab's CalciumPlasticity discretisation (``plasticity_rules._calcium``) in float64.

    Per synapse and step n, with q = exp(-dt / tau_calcium):
      c   <- c q + c_pre * pre_arrival + c_post * post         (jumps first)
      rho <- rho + dt/tau_weight * [ rho (1 - rho)(rho - rho*)
                                   + gamma_p (1 - rho) [c > theta_p]
                                   - gamma_d rho [c > theta_d] ]
      rho is clipped to [0, 1] (snnlab clips the weight to [w_min, w_max]).
    The thresholds see the calcium after this step's jumps. Without noise.
    ``time_p`` and ``time_d`` count the steps with c above each threshold.
    """

    def __init__(self, rho0, *, dt, **params):
        p = dict(GB_DP, **params)
        self.p = p
        self.dt = float(dt)
        self.rho = np.array(rho0, dtype=np.float64, copy=True)
        self.c = np.zeros_like(self.rho)
        self.time_p = np.zeros_like(self.rho)
        self.time_d = np.zeros_like(self.rho)
        self.steps = 0

    def run(self, pre, post):
        """Advance over arrivals ``pre`` [steps, n_pre] and spikes ``post`` [steps, n_post]."""
        p = self.p
        pre = np.asarray(pre, dtype=np.float64)
        post = np.asarray(post, dtype=np.float64)
        q = math.exp(-self.dt / p["tau_calcium"])
        rate = self.dt / p["tau_weight"]
        rho, c = self.rho, self.c
        for n in range(pre.shape[0]):
            c = c * q + p["c_pre"] * pre[n][:, None] + p["c_post"] * post[n][None, :]
            above_p = c > p["theta_p"]
            above_d = c > p["theta_d"]
            drift = rho * (1 - rho) * (rho - p["rho_star"])
            drift = drift + p["gamma_p"] * (1 - rho) * above_p
            drift = drift - p["gamma_d"] * rho * above_d
            rho = np.clip(rho + rate * drift, 0.0, 1.0)
            self.time_p += above_p
            self.time_d += above_d
        self.rho, self.c = rho, c
        self.steps += pre.shape[0]
        return self.rho.copy()

    def fractions(self):
        """Fractions of time above theta_p and theta_d so far (alpha_p, alpha_d)."""
        return self.time_p / max(self.steps, 1), self.time_d / max(self.steps, 1)


def gb_mean_field(alpha_p, alpha_d, *, sigma=0.0, **params):
    """Graupner & Brunel's reduction during a stimulation protocol.

    With alpha_p, alpha_d the fractions of time the calcium spends above the
    thresholds, and the bistable term neglected during stimulation, rho is an
    Ornstein-Uhlenbeck process with
      rho_bar = Gamma_p / (Gamma_p + Gamma_d),  Gamma_x = gamma_x alpha_x
      tau_eff = tau / (Gamma_p + Gamma_d)
      sigma_rho^2 = sigma^2 (alpha_p + alpha_d) / (Gamma_p + Gamma_d)
    Returns rho_bar, tau_eff (ms) and sigma_rho^2.
    """
    p = dict(GB_DP, **params)
    gp = p["gamma_p"] * np.asarray(alpha_p, dtype=float)
    gd = p["gamma_d"] * np.asarray(alpha_d, dtype=float)
    total = gp + gd
    with np.errstate(divide="ignore", invalid="ignore"):
        rho_bar = np.where(total > 0, gp / total, np.nan)
        tau_eff = np.where(total > 0, p["tau_weight"] / total, np.inf)
        var = np.where(
            total > 0, sigma**2 * (np.asarray(alpha_p) + np.asarray(alpha_d)) / total, 0
        )
    return rho_bar, tau_eff, var


def gb_transitions(alpha_p, alpha_d, duration_ms, *, sigma, **params):
    """UP and DOWN transition probabilities after a protocol (mean-field, OU).

    U: a synapse starting at rho = 0 ends above rho*; D: starting at rho = 1, it
    ends below rho*. With sigma = 0 these are 0 or 1 (the deterministic limit).
    """
    from scipy.special import erf

    p = dict(GB_DP, **params)
    rho_bar, tau_eff, var = gb_mean_field(alpha_p, alpha_d, sigma=sigma, **params)
    decay = np.exp(-duration_ms / tau_eff)
    mean_up = rho_bar * (1 - decay)  # from rho = 0
    mean_down = rho_bar + (1 - rho_bar) * decay  # from rho = 1
    spread = np.sqrt(var * (1 - decay**2))
    with np.errstate(divide="ignore", invalid="ignore"):
        if sigma > 0:
            up = 0.5 * (1 + erf((mean_up - p["rho_star"]) / spread))
            down = 0.5 * (1 - erf((mean_down - p["rho_star"]) / spread))
        else:
            up = (mean_up > p["rho_star"]).astype(float)
            down = (mean_down < p["rho_star"]).astype(float)
    return np.nan_to_num(up), np.nan_to_num(down)


def gb_strength_change(up, down, *, beta=0.5, b=5.0):
    """Mean weight after / before (Brian2's Graupner_Brunel_2012 example).

    beta is the initial fraction of synapses in the DOWN state, b = w_UP / w_DOWN.
    """
    up, down = np.asarray(up, dtype=float), np.asarray(down, dtype=float)
    after = (
        (1 - up) * beta + down * (1 - beta) + b * (up * beta + (1 - down) * (1 - beta))
    )
    return after / (beta + (1 - beta) * b)


def calcium_fractions_poisson(
    rate_pre, rate_post, *, dt, duration_s, rng, delay_ms=0.0, **params
):
    """Fractions of time above theta_p, theta_d for independent Poisson trains.

    A Monte-Carlo estimate (one synapse per rate pair, ``duration_s`` long) of
    the alpha_p, alpha_d that enter ``gb_mean_field``. The delay does not change
    the fractions for independent trains, so it only shifts the pre train.
    """
    p = dict(GB_DP, **params)
    steps = int(round(duration_s * 1000 / dt))
    q = math.exp(-dt / p["tau_calcium"])
    pre = poisson_trains(rate_pre, steps, 1, dt, rng)[:, 0].astype(float)
    post = poisson_trains(rate_post, steps, 1, dt, rng)[:, 0].astype(float)
    shift = int(round(delay_ms / dt))
    if shift:
        pre = np.concatenate([np.zeros(shift), pre[:-shift]])
    jumps = p["c_pre"] * pre + p["c_post"] * post
    calcium = lfilter([1.0], [1.0, -q], jumps)
    return float(np.mean(calcium > p["theta_p"])), float(
        np.mean(calcium > p["theta_d"])
    )
