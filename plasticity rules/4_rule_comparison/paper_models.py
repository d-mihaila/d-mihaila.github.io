"""The papers' own experiments, in float64 NumPy (section 4, part 1).

Nothing here imports snnlab. Each function reproduces one figure of one paper
with that paper's neuron, protocol and parameters. Section 1 already showed
that snnlab's rules equal the float64 references in ``common/plasticity_reference.py``;
these models use the same equations, written for speed:

- van Rossum, Bi & Turrigiano (2000)
    Fig. 2a, 2c   one synapse, 60 pairings, multiplicative noise (Eqs. 1-2)
    Fig. 5        the paper's integrate-and-fire neuron, two sets of 50 inputs,
                  restricted pairing, noise, with and without activity-dependent
                  scaling (ADS, Eq. 3). Pure-Python event loop (one neuron).
- Gütig, Aharonov, Rotter & Sompolinsky (2003)
    Fig. 1A       the update functions f+(w), f-(w)
    Fig. 2A       linear Poisson neuron, N = 100: analytic (Eq. 19, Eq. 25) and a
                  continuous-time simulation (all neurons of the figure at once)
    Fig. 2B, 2C   conductance integrate-and-fire neuron, N = 1000, alpha synapses,
                  0.1-ms Bernoulli inputs (all neurons of both panels at once)
- Graupner & Brunel (2012)
    Fig. 2A, 2B   calcium transients of a spike pair; time above the thresholds
                  and the asymptotic efficacy rho_bar against Delta t (DP set)
    (+ the DP STDP curve of Fig. 2C, analytic, with and without noise)

Conventions are the papers' (continuous time where the paper is continuous):
van Rossum pairs a synaptic event with a spike in the same 0.1-ms step as "event
first" (the event can trigger the spike); Gütig counts Delta t = 0 as depression,
as his Eq. 1 does. snnlab instead never pairs spikes of the same step; at 0.1 ms
that matters little (notebook 1.4 counted these pairs).
"""

from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
import plasticity_reference as ref  # noqa: E402

try:  # optional: a JIT for the integrate-and-fire voltage loop (2-5x faster)
    from numba import njit
except ImportError:  # the pure NumPy loop gives the same numbers
    njit = None


def _say(msg):
    print(msg, flush=True)


# ===========================================================================
# van Rossum et al. (2000), Fig. 2: one synapse, 60 pairings
# ===========================================================================

VR_FIG2 = dict(
    c_p_pS=7.0,  # potentiation per pairing fitted to Bi & Poo (Methods)
    c_d=0.003,  # relative depression per pairing
    sigma=0.015,  # multiplicative noise (Eqs. 1-2)
    pairings=60,
    drive_mV=70.0,  # EPSC = conductance x 70 mV (cells held at -70 mV, E_AMPA = 0)
)


def vr_fig2_fit(sizes_pa, *, c_p_pS, c_d, pairings, drive_mV, **_):
    """The paper's fit lines: relative change (%) after the pairings, no noise.

    Potentiation adds c_p per pairing, so the relative change is pairings*c_p/w
    ("inversely proportional to the synaptic size"); depression removes c_d w per
    pairing, a constant relative change.
    """
    w = np.asarray(sizes_pa, dtype=float) / drive_mV * 1000.0  # pA / mV = nS -> pS
    potentiation = 100.0 * pairings * c_p_pS / w
    depression = np.full_like(w, 100.0 * ((1.0 - c_d) ** pairings - 1.0))
    return potentiation, depression


def vr_fig2_simulate(sizes_pa, rng, *, c_p_pS, c_d, sigma, pairings, drive_mV, **_):
    """Fig. 2c: apply Eq. 1 (or Eq. 2) ``pairings`` times with multiplicative noise.

    Every pairing changes w by (c_p + nu w) (potentiation) or (-c_d w + nu w)
    (depression), nu ~ N(0, sigma^2), as the paper's Eqs. 1-2 at the pairing
    interval of the experiment (the timing factor is folded into c_p and c_d).
    ``sizes_pa`` may have any shape; returns the relative changes (%).
    """
    w0 = np.asarray(sizes_pa, dtype=float) / drive_mV * 1000.0
    wp, wd = w0.copy(), w0.copy()
    for _ in range(pairings):
        wp = wp + c_p_pS + sigma * rng.standard_normal(wp.shape) * wp
        wd = wd - c_d * wd + sigma * rng.standard_normal(wd.shape) * wd
    return 100.0 * (wp / w0 - 1.0), 100.0 * (wd / w0 - 1.0)


# ===========================================================================
# van Rossum et al. (2000), Fig. 5: competition only with scaling
# ===========================================================================

# Materials and Methods ("Simulation details") and Fig. 5.
VR_NEURON = dict(
    c_pF=200.0,  # 20 ms x 100 MOhm
    g_l_nS=10.0,  # 100 MOhm input resistance
    e_l=-60.0,
    v_th=-50.0,
    v_reset=-60.0,  # reset to rest, no refractory period
    e_exc=0.0,
    e_inh=-70.0,
    tau_exc_ms=5.0,
    tau_inh_ms=5.0,
    n_set=50,  # two sets of 50 excitatory synapses
    n_inh=25,
    rate_exc=20.0,
    rate_inh=20.0,
    g_inh_nS=2.0,  # 2000 pS, fixed
)
VR_RULE = dict(c_p_pS=1.0, c_d=0.003, sigma=0.015, tau_ms=20.0)  # c_p = 1 pS in simulations
VR_SCALING = dict(goal_hz=20.0, tau_s=100.0, beta=4e-5, gamma=1e-7)  # Eq. 3
VR_FIG5 = dict(
    phase_s=5000.0,  # 0-5000 s uncorrelated, 5000-10000 set A, 10000-15000 set B
    correlation=0.2,  # the "Corr" axis of Fig. 5
    w0_pS=333.0,  # start at c_p/c_d
)


def _vr_chunk_inputs(rng, steps, dt_ms, phase, *, n_set, rate_exc, n_inh, rate_inh, correlation):
    """Arrivals of one chunk: (step, synapse) sorted by step, and inhibitory counts.

    Uncorrelated synapses are independent Poisson trains. The correlated set uses
    the paper's method: N = 1/c source trains; in every time step each synapse of
    the set picks one source at random and spikes if that source spikes, which
    gives a pairwise correlation 1/N at zero lag and keeps each rate at r.
    """
    p = rate_exc * dt_ms / 1000.0
    steps_list, syn_list = [], []
    for s, correlated in ((0, phase == "A"), (1, phase == "B")):
        offset = s * n_set
        if not correlated:
            counts = rng.poisson(rate_exc * steps * dt_ms / 1000.0, n_set)
            steps_list.append(rng.integers(0, steps, counts.sum()))
            syn_list.append(np.repeat(np.arange(n_set), counts) + offset)
        else:
            n_src = max(1, int(round(1.0 / correlation)))
            src = rng.random((steps, n_src)) < p  # source trains, rate r each
            active = np.flatnonzero(src.any(axis=1))
            if active.size:
                picks = rng.integers(0, n_src, (active.size, n_set))
                fire = np.take_along_axis(src[active], picks, axis=1)
                k, j = np.nonzero(fire)
                steps_list.append(active[k])
                syn_list.append(j + offset)
    step = np.concatenate(steps_list) if steps_list else np.empty(0, np.int64)
    syn = np.concatenate(syn_list) if syn_list else np.empty(0, np.int64)
    order = np.argsort(step, kind="stable")
    inh_steps = rng.integers(0, steps, rng.poisson(rate_inh * n_inh * steps * dt_ms / 1000.0))
    inh = np.bincount(inh_steps, minlength=steps).astype(float)
    return step[order].tolist(), syn[order].tolist(), inh.tolist()


def vr_fig5_run(
    *,
    ads,
    seed,
    phase_s=VR_FIG5["phase_s"],
    correlation=VR_FIG5["correlation"],
    w0_pS=VR_FIG5["w0_pS"],
    dt_ms=0.1,
    k_stdp=1.0,
    k_ads=1.0,
    record_s=1.0,
    snapshot_s=10.0,
    neuron=None,
    rule=None,
    scaling=None,
    label="",
):
    """One run of Fig. 5 (a: ads=False; b: ads=True). Returns a dict of arrays.

    The neuron of the paper's Methods (conductance LIF, exponential synapses),
    100 plastic synapses in two sets of 50, 25 fixed inhibitory synapses.
    STDP (Eqs. 1-2): restricted nearest-spike pairing, as the paper states: only
    the first synaptic event after a spike depresses, only the first spike after
    an event potentiates; every change carries its own noise nu w.
    ADS (Eq. 3): a(t) with time constant tau, dw/dt = beta w e + gamma w int(e),
    e = a_goal - a; the sensor starts at the goal (snnlab's convention).
    k_stdp, k_ads > 1 run the model faster (c_p, c_d x k; sigma x sqrt(k);
    tau / k, beta x k, gamma x k^2) for a quick check only; pass a phase_s
    shortened by the same factor.

    Per step: arrivals (depression, then the conductance jump), the voltage
    (exponential Euler), and a spike (potentiation of every synapse whose latest
    event has not been paired yet, including events of this step).
    """
    nrn = dict(VR_NEURON, **(neuron or {}))
    rl = dict(VR_RULE, **(rule or {}))
    sc = dict(VR_SCALING, **(scaling or {}))
    n_syn = 2 * nrn["n_set"]
    c_p = rl["c_p_pS"] * k_stdp / 1000.0  # nS
    c_d = rl["c_d"] * k_stdp
    sigma = rl["sigma"] * math.sqrt(k_stdp)
    tau_a = sc["tau_s"] / k_ads
    beta, gamma = sc["beta"] * k_ads, sc["gamma"] * k_ads**2
    goal = sc["goal_hz"]

    rng = np.random.default_rng(seed)
    gauss = random.Random(seed + 1).gauss
    chunk_steps = int(round(1000.0 / dt_ms))  # 1-s chunks
    phases = (None, "A", "B")
    chunks_per_phase = int(round(phase_s))
    n_chunks = 3 * chunks_per_phase
    rec_every = max(1, int(round(record_s)))
    snap_every = max(1, int(round(snapshot_s)))

    # Kernel table: exp(-lag dt / tau) for lags below 15 tau (beyond: zero).
    max_lag = int(15 * rl["tau_ms"] / dt_ms)
    kernel = [math.exp(-k * dt_ms / rl["tau_ms"]) for k in range(max_lag)]

    w = [w0_pS / 1000.0] * n_syn  # nS
    pre_step = [-(10**12)] * n_syn  # latest arrival
    dep_epoch = [-1] * n_syn  # post-spike epoch of the latest arrival
    pending = []  # synapses with an arrival since the latest spike
    in_pending = [False] * n_syn
    epoch, last_post = -1, -(10**12)

    de = math.exp(-dt_ms / nrn["tau_exc_ms"])
    di = math.exp(-dt_ms / nrn["tau_inh_ms"])
    gl, el, ee, ei = nrn["g_l_nS"], nrn["e_l"], nrn["e_exc"], nrn["e_inh"]
    cap, v_th, v_reset, g_inh = nrn["c_pF"], nrn["v_th"], nrn["v_reset"], nrn["g_inh_nS"]
    gl_el = gl * el
    ge = gi = 0.0
    v = el
    # scaling state
    a_rate, integral, log_gain = goal, 0.0, 0.0
    a_decay = math.exp(-dt_ms / 1000.0 / tau_a)
    a_jump = 1.0 / tau_a
    dt_s = dt_ms / 1000.0
    apply_every = int(round(10.0 / dt_ms))  # apply the accumulated factor every 10 ms

    t_rec, w_a, w_b, rate, sensor = [], [], [], [], []
    snaps_t, snaps = [], []
    spikes_since = 0
    t_global = 0
    started = time.perf_counter()
    for c in range(n_chunks):
        phase = phases[min(c // chunks_per_phase, 2)]
        ev_step, ev_syn, inh = _vr_chunk_inputs(
            rng,
            chunk_steps,
            dt_ms,
            phase,
            n_set=nrn["n_set"],
            rate_exc=nrn["rate_exc"],
            n_inh=nrn["n_inh"],
            rate_inh=nrn["rate_inh"],
            correlation=correlation,
        )
        n_ev, p = len(ev_step), 0
        for n in range(chunk_steps):
            t = t_global + n
            ge *= de
            gi = gi * di + g_inh * inh[n]
            while p < n_ev and ev_step[p] == n:
                j = ev_syn[p]
                p += 1
                if dep_epoch[j] != epoch and epoch >= 0:  # first event after a spike
                    lag = t - last_post
                    if lag < max_lag:
                        wj = w[j]
                        wj += (-c_d * wj + gauss(0.0, sigma) * wj) * kernel[lag]
                        w[j] = wj if wj > 0.0 else 0.0
                dep_epoch[j] = epoch
                pre_step[j] = t
                if not in_pending[j]:
                    in_pending[j] = True
                    pending.append(j)
                ge += w[j]
            gt = gl + ge + gi
            vinf = (gl_el + ge * ee + gi * ei) / gt
            v = vinf + (v - vinf) * math.exp(-dt_ms * gt / cap)
            spiked = v >= v_th
            if spiked:
                v = v_reset
                spikes_since += 1
                for j in pending:  # first spike after these events
                    lag = t - pre_step[j]
                    if lag < max_lag:
                        wj = w[j]
                        wj += (c_p + gauss(0.0, sigma) * wj) * kernel[lag]
                        w[j] = wj if wj > 0.0 else 0.0
                    in_pending[j] = False
                pending.clear()
                epoch += 1
                last_post = t
            if ads:
                a_rate = a_rate * a_decay + (a_jump if spiked else 0.0)
                err = goal - a_rate
                integral += err * dt_s
                log_gain += math.log1p(dt_s * (beta * err + gamma * integral))
                if n % apply_every == 0 and log_gain != 0.0:
                    f = math.exp(log_gain)
                    w = [x * f for x in w]
                    log_gain = 0.0
        t_global += chunk_steps
        if (c + 1) % rec_every == 0:
            t_rec.append((c + 1) * chunk_steps * dt_ms / 1000.0)
            n_set = nrn["n_set"]
            w_a.append(sum(w[:n_set]) / n_set)
            w_b.append(sum(w[n_set:]) / n_set)
            rate.append(spikes_since / (rec_every * chunk_steps * dt_ms / 1000.0))
            sensor.append(a_rate if ads else float("nan"))
            spikes_since = 0
        if (c + 1) % snap_every == 0:
            snaps_t.append((c + 1) * chunk_steps * dt_ms / 1000.0)
            snaps.append(list(w))
        if c == 9 or (c + 1) % 1000 == 0 or c + 1 == n_chunks:
            spent = time.perf_counter() - started
            _say(
                f"  vR Fig. 5 {label}: {c + 1}/{n_chunks} s simulated, rate "
                f"{rate[-1] if rate else float('nan'):.1f} Hz | {spent / 60:.1f} min, "
                f"about {spent / (c + 1) * (n_chunks - c - 1) / 60:.1f} min left"
            )
    return dict(
        t_s=np.array(t_rec),
        w_a_pS=1000.0 * np.array(w_a),
        w_b_pS=1000.0 * np.array(w_b),
        rate_hz=np.array(rate),
        sensor_hz=np.array(sensor),
        snapshot_t_s=np.array(snaps_t),
        snapshots_pS=1000.0 * np.array(snaps, dtype=float),
        phase_s=np.array(phase_s),
        correlation=np.array(correlation),
        n_set=np.array(nrn["n_set"]),
        goal_hz=np.array(goal),
        wall_s=np.array(time.perf_counter() - started),
    )


# ===========================================================================
# Gütig et al. (2003), Fig. 1A and Fig. 2
# ===========================================================================

GUTIG_FIG1_MU = (0.0, 0.02, 0.15, 0.5, 1.0)
GUTIG_FIG2A = dict(n_syn=100, alpha=1.05, mus=(0.0, 0.024, 0.04, 1.0), rates=(10, 15, 20, 25, 30, 35, 40))
GUTIG_FIG2BC = dict(
    mus=(0.0, 0.04, 0.08, 1.0),
    rates=(10, 15, 20, 25, 30, 35, 40),  # 2B, alpha = 1.05
    alphas=tuple(np.round(np.linspace(1.0, 1.1, 11), 3)),  # 2C, r = 10 Hz
    alpha_b=1.05,
    rate_c=10.0,
)
GUTIG_TAU_MS = 20.0
# The integrate-and-fire neuron of Materials and Methods.
GUTIG_IF = dict(
    c_pF=200.0,
    g_l_nS=10.0,  # R_m = 100 MOhm
    e_l=-70.0,
    v_th=-54.0,
    v_reset=-70.0,  # reset to rest, no refractory period
    e_exc=0.0,
    e_inh=-70.0,
    g_exc_nS=30.0,  # g_bar: Q_exc = 0.04 pC at threshold
    g_inh_nS=50.0,  # Q_inh = 0.02 pC
    tau_syn_ms=5.0,
    n_exc=1000,
    n_inh=200,
    rate_inh=10.0,
)


def gutig_update_functions(w, mu, alpha=1.0):
    """Fig. 1A: f+(w) = (1 - w)^mu and f-(w) = alpha w^mu (0^0 = 1)."""
    w = np.asarray(w, dtype=float)
    return np.power(1.0 - w, mu), alpha * np.power(w, mu)


def gutig_linear_rate_theory(rates, mu, alpha, n_syn, tau_ms=GUTIG_TAU_MS):
    """Fig. 2A lines: output rate of the linear Poisson neuron after learning.

    mu > 0: the homogeneous fixed point, Eq. 19 (stable for these parameters);
    r_post = r w*. mu = 0 (additive): Eq. 25, n_up = 1/(2 tau r N (alpha - 1)),
    r_post = n_up r = 1/(2 tau N (alpha - 1)), capped at r (all synapses up).
    """
    r = np.asarray(rates, dtype=float)
    tau_s = tau_ms / 1000.0
    if mu == 0:
        n_up = np.minimum(1.0, 1.0 / (2 * tau_s * r * n_syn * (alpha - 1.0)))
        return n_up * r
    return r * ref.gutig_eq19(alpha, mu, tau_s * r * n_syn)


def gutig_linear_run(mus, alphas, rates, lams, *, n_syn, seconds, chunk_ms=20.0, w0=0.5,
                     tau_ms=GUTIG_TAU_MS, seed=0, record_s=50.0, label=""):
    """Fig. 2A symbols: spiking linear Poisson neurons, one per (mu, alpha, rate).

    The paper's model: every presynaptic spike at synapse i triggers a
    postsynaptic spike with probability w_i / N, a vanishing delay later.
    All-to-all pairing, Delta w = +lambda (1 - w)^mu K or -lambda alpha w^mu K,
    K = exp(-|Delta t| / tau), w clipped to [0, 1] (needed for mu = 0).

    Continuous time: spike times are drawn uniformly inside each chunk and every
    pair is ordered exactly. Weights are held fixed within a chunk (20 ms) and
    the chunk's changes are applied at its end (an O(lambda) approximation).
    Returns the rate of every neuron over time and the final weights.
    """
    mus, alphas = np.asarray(mus, float), np.asarray(alphas, float)
    rates, lams = np.asarray(rates, float), np.asarray(lams, float)
    n_b, n = len(mus), int(n_syn)
    rng = np.random.default_rng(seed)
    tau = tau_ms / 1000.0
    tc = chunk_ms / 1000.0
    n_chunks = int(round(seconds / tc))
    rec_every = max(1, int(round(record_s / tc)))
    w = np.full((n_b, n), float(w0))
    xs = np.zeros((n_b, n))  # pre traces at chunk start
    ys = np.zeros(n_b)  # post traces at chunk start
    counts_post = np.zeros(n_b)
    t_rec, r_rec, wmean_rec = [], [], []
    started = time.perf_counter()
    decay_chunk = math.exp(-tc / tau)
    for c in range(n_chunks):
        n_ev = rng.poisson(n * rates * tc)
        eb = np.repeat(np.arange(n_b), n_ev)
        ej = rng.integers(0, n, eb.size)
        et = rng.random(eb.size) * tc
        wv = w[eb, ej]
        trig = rng.random(eb.size) < wv / n
        pb, pt = eb[trig], et[trig]
        # Depression at every arrival: post spikes strictly before it.
        y_ev = ys[eb] * np.exp(-et / tau)
        for b, t in zip(pb.tolist(), pt.tolist(), strict=True):
            later = (eb == b) & (et > t)
            y_ev[later] += np.exp(-(et[later] - t) / tau)
        f_minus = alphas[eb] * np.power(wv, mus[eb])
        dw = np.bincount(eb * n + ej, weights=-lams[eb] * f_minus * y_ev, minlength=n_b * n)
        dw = dw.reshape(n_b, n)
        # Potentiation at every post spike: arrivals up to and including its trigger.
        for b, t in zip(pb.tolist(), pt.tolist(), strict=True):
            sel = (eb == b) & (et <= t)
            x = xs[b] * math.exp(-t / tau) + np.bincount(
                ej[sel], weights=np.exp(-(t - et[sel]) / tau), minlength=n
            )
            dw[b] += lams[b] * np.power(1.0 - w[b], mus[b]) * x
        # Traces to the end of the chunk, then the weights.
        xs = xs * decay_chunk + np.bincount(
            eb * n + ej, weights=np.exp(-(tc - et) / tau), minlength=n_b * n
        ).reshape(n_b, n)
        ys = ys * decay_chunk + np.bincount(pb, weights=np.exp(-(tc - pt) / tau), minlength=n_b)
        w = np.clip(w + dw, 0.0, 1.0)
        counts_post += np.bincount(pb, minlength=n_b)
        if (c + 1) % rec_every == 0:
            t_rec.append((c + 1) * tc)
            r_rec.append(counts_post / (rec_every * tc))
            wmean_rec.append(w.mean(axis=1))
            counts_post = np.zeros(n_b)
        if (c + 1) % max(1, n_chunks // 10) == 0:
            spent = time.perf_counter() - started
            _say(
                f"  Gütig linear neuron {label}: {(c + 1) * tc:7.0f}/{seconds:.0f} s | "
                f"{spent / 60:.1f} min, about {spent / (c + 1) * (n_chunks - c - 1) / 60:.1f} min left"
            )
    return dict(
        t_s=np.array(t_rec),
        rate_hz=np.array(r_rec),  # [records, neurons]
        w_mean=np.array(wmean_rec),
        w_final=w,
        wall_s=np.array(time.perf_counter() - started),
    )


def _v_loop_numpy(v, vinf, dec, v_th, v_reset, spikes):
    for m in range(vinf.shape[0]):
        v = vinf[m] + (v - vinf[m]) * dec[m]
        hit = v >= v_th
        spikes[m] = hit
        v = np.where(hit, v_reset, v)
    return v


if njit is not None:

    @njit(cache=True)
    def _v_loop_jit(v, vinf, dec, v_th, v_reset, spikes):  # pragma: no cover - optional
        v = v.copy()
        for m in range(vinf.shape[0]):
            for b in range(v.shape[0]):
                x = vinf[m, b] + (v[b] - vinf[m, b]) * dec[m, b]
                if x >= v_th:
                    spikes[m, b] = True
                    x = v_reset
                v[b] = x
        return v

    _v_loop = _v_loop_jit
else:
    _v_loop = _v_loop_numpy


def gutig_if_run(mus, alphas, rates, lams, *, seconds, dt_ms=0.1, chunk_steps=100, w0=0.5,
                 tau_ms=GUTIG_TAU_MS, seed=0, record_s=50.0, neuron=None, label=""):
    """Fig. 2B, 2C: Gütig's integrate-and-fire neuron, one per (mu, alpha, rate).

    C_m dV/dt = (V_rest - V)/R_m + g_exc (E_exc - V) + g_inh (E_inh - V),
    g_A(t) = g_bar_A sum_j w_j sum_spikes (t - t_j) exp(-(t - t_j)/tau_A) with t in
    seconds (this gives the paper's Q_exc = 0.04 pC and Q_inh = 0.02 pC).
    1000 plastic excitatory synapses (Bernoulli inputs at rate r in 0.1-ms bins,
    w in [0, 1], starting at 0.5) and 200 inhibitory ones fixed at 1 (10 Hz).
    All-to-all pairing; Delta t = t_post - t_pre <= 0 depresses (the paper's Eq. 1),
    so a spike and an arrival in the same bin depress.

    Weights are held fixed within a chunk (10 ms) for the conductances and the
    weight factors; the chunk's changes are applied at its end (O(lambda) error).
    """
    nrn = dict(GUTIG_IF, **(neuron or {}))
    mus, alphas = np.asarray(mus, float), np.asarray(alphas, float)
    rates, lams = np.asarray(rates, float), np.asarray(lams, float)
    n_b, n = len(mus), int(nrn["n_exc"])
    rng = np.random.default_rng(seed)
    dt_s = dt_ms / 1000.0
    a_syn = math.exp(-dt_ms / nrn["tau_syn_ms"])
    b_alpha, a_alpha = [0.0, dt_s * a_syn], [1.0, -2.0 * a_syn, a_syn**2]
    zi_e, zi_i = np.zeros((2, n_b)), np.zeros((2, n_b))
    q = math.exp(-dt_ms / tau_ms)
    m_steps = int(chunk_steps)
    n_chunks = int(round(seconds * 1000.0 / dt_ms / m_steps))
    rec_every = max(1, int(round(record_s * 1000.0 / dt_ms / m_steps)))
    w = np.full((n_b, n), float(w0))
    xs = np.zeros((n_b, n))  # pre traces after the previous chunk's last step
    y_prev = np.zeros(n_b)
    v = np.full(n_b, nrn["e_l"])
    p_exc = rates * dt_s
    p_inh = nrn["rate_inh"] * dt_s
    powers = q ** np.arange(m_steps + 1)
    counts_post = np.zeros(n_b)
    t_rec, r_rec, wmean_rec = [], [], []
    started = time.perf_counter()
    step_index = np.arange(m_steps)
    for c in range(n_chunks):
        counts = rng.binomial(n, p_exc[None, :], size=(m_steps, n_b))
        flat = counts.ravel()  # m-major
        em = np.repeat(np.repeat(step_index, n_b), flat)
        eb = np.repeat(np.tile(np.arange(n_b), m_steps), flat)
        ej = rng.integers(0, n, em.size)
        wv = w[eb, ej]
        u_e = np.bincount(em * n_b + eb, weights=wv, minlength=m_steps * n_b).reshape(m_steps, n_b)
        u_i = rng.binomial(nrn["n_inh"], p_inh, size=(m_steps, n_b)).astype(float)
        ge, zi_e = lfilter(b_alpha, a_alpha, u_e, axis=0, zi=zi_e)
        gi, zi_i = lfilter(b_alpha, a_alpha, u_i, axis=0, zi=zi_i)
        ge = nrn["g_exc_nS"] * ge
        gi = nrn["g_inh_nS"] * gi
        gt = nrn["g_l_nS"] + ge + gi
        vinf = (nrn["g_l_nS"] * nrn["e_l"] + ge * nrn["e_exc"] + gi * nrn["e_inh"]) / gt
        dec = np.exp(-dt_ms * gt / nrn["c_pF"])
        spikes = np.zeros((m_steps, n_b), dtype=bool)
        v = _v_loop(v, vinf, dec, nrn["v_th"], nrn["v_reset"], spikes)
        # Post traces after each step's spikes (Delta t = 0 included in depression).
        y, _ = lfilter([1.0], [1.0, -q], spikes.astype(float), axis=0, zi=(q * y_prev)[None, :])
        dep = -lams[eb] * alphas[eb] * np.power(wv, mus[eb]) * y[em, eb]
        dw = np.bincount(eb * n + ej, weights=dep, minlength=n_b * n).reshape(n_b, n)
        # Potentiation: arrivals strictly before the spike's bin.
        pm, pb = np.nonzero(spikes)
        if pm.size:
            order = np.argsort(eb, kind="stable")  # by neuron, then by step
            starts = np.searchsorted(eb[order], np.arange(n_b + 1))
            for m, b in zip(pm.tolist(), pb.tolist(), strict=True):
                idx = order[starts[b] : starts[b + 1]]
                idx = idx[: np.searchsorted(em[idx], m)]  # steps < m
                x = xs[b] * powers[m + 1]  # traces of earlier chunks
                if idx.size:
                    x = x + np.bincount(ej[idx], weights=powers[m - em[idx]], minlength=n)
                dw[b] += lams[b] * np.power(1.0 - w[b], mus[b]) * x
        xs = xs * powers[m_steps] + np.bincount(
            eb * n + ej, weights=powers[m_steps - 1 - em], minlength=n_b * n
        ).reshape(n_b, n)
        y_prev = y[-1]
        w = np.clip(w + dw, 0.0, 1.0)
        counts_post += spikes.sum(axis=0)
        if (c + 1) % rec_every == 0:
            t_rec.append((c + 1) * m_steps * dt_s)
            r_rec.append(counts_post / (rec_every * m_steps * dt_s))
            wmean_rec.append(w.mean(axis=1))
            counts_post = np.zeros(n_b)
        if (c + 1) % max(1, n_chunks // 20) == 0:
            spent = time.perf_counter() - started
            _say(
                f"  Gütig IF neuron {label}: {(c + 1) * m_steps * dt_s:7.0f}/{seconds:.0f} s | "
                f"{spent / 60:.1f} min, about {spent / (c + 1) * (n_chunks - c - 1) / 60:.1f} min left"
            )
    return dict(
        t_s=np.array(t_rec),
        rate_hz=np.array(r_rec),
        w_mean=np.array(wmean_rec),
        w_final=w,
        wall_s=np.array(time.perf_counter() - started),
    )


# ===========================================================================
# Graupner & Brunel (2012), Fig. 2A, 2B (and the DP curve of Fig. 2C)
# ===========================================================================


def gb_pair_calcium(dt_pair_ms, params, t_ms):
    """Calcium of one pre-post pair (Fig. 2A): pre at 0 (+ delay D), post at Delta t."""
    p = params
    t = np.asarray(t_ms, dtype=float)
    pre_t = p["delay_ms"]
    c = np.where(t >= pre_t, p["c_pre"] * np.exp(-(t - pre_t) / p["tau_calcium"]), 0.0)
    c += np.where(t >= dt_pair_ms, p["c_post"] * np.exp(-(t - dt_pair_ms) / p["tau_calcium"]), 0.0)
    return c


def gb_fig2b(params, dts_ms, *, period_ms=1000.0, grid_ms=0.005, span_ms=(-250.0, 600.0)):
    """Fraction of time above theta_d and theta_p, and rho_bar, against Delta t.

    One pair per period (the protocol: 60 pairs at 1 Hz), so the fractions are the
    time above threshold per pair divided by 1 s. rho_bar = Gamma_p / (Gamma_p +
    Gamma_d), Gamma_x = gamma_x alpha_x (the paper's mean-field reduction).
    """
    t = np.arange(span_ms[0], span_ms[1], grid_ms)
    a_p, a_d = [], []
    for dt_pair in dts_ms:
        c = gb_pair_calcium(dt_pair, params, t)
        a_p.append(np.count_nonzero(c > params["theta_p"]) * grid_ms / period_ms)
        a_d.append(np.count_nonzero(c > params["theta_d"]) * grid_ms / period_ms)
    a_p, a_d = np.array(a_p), np.array(a_d)
    rho_bar, tau_eff, _ = ref.gb_mean_field(a_p, a_d, sigma=params["sigma"], **ref.gb_rule_params(params))
    return a_p, a_d, rho_bar, tau_eff


def gb_stdp_curve(params, a_p, a_d, *, pairs=60, period_ms=1000.0, sigma=None):
    """Change in synaptic strength after the protocol (Fig. 2C, analytic).

    UP/DOWN transition probabilities of the OU reduction, then the mean strength
    after/before with a fraction beta of synapses starting DOWN and b = w1/w0.
    sigma = None uses the set's noise; sigma = 0 is the noise-free limit.
    """
    s = params["sigma"] if sigma is None else sigma
    up, down = ref.gb_transitions(a_p, a_d, pairs * period_ms, sigma=s, **ref.gb_rule_params(params))
    return ref.gb_strength_change(up, down, beta=params["beta"], b=params["b"])


def gb_poisson_curve(params, rates_hz, *, seconds=10.0, dt_ms=0.1, rng=None, mc_seconds=20.0, rho0=0.5):
    """Weight after / before ``seconds`` of Poisson firing, pre = post rate (cf. Fig. 4C).

    Two versions of the same set:
    - "paper": the paper's analysis with noise, synapses starting in the DOWN or
      UP state (a fraction beta DOWN), transition probabilities of the OU reduction.
    - "network": as the networks run it (common/calcium_rule.py): no noise, every
      synapse at rho0 = 0.5, rho relaxes to rho_bar with tau_eff (cubic term
      neglected); strength w0 (1 + (b - 1) rho).
    The fractions of time above the thresholds are Monte-Carlo estimates.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    paper, network = [], []
    rule = ref.gb_rule_params(params)
    for r in rates_hz:
        a_p, a_d = ref.calcium_fractions_poisson(r, r, dt=dt_ms, duration_s=mc_seconds, rng=rng, **rule)
        up, down = ref.gb_transitions(a_p, a_d, seconds * 1000.0, sigma=params["sigma"], **rule)
        paper.append(float(ref.gb_strength_change(up, down, beta=params["beta"], b=params["b"])))
        rho_bar, tau_eff, _ = ref.gb_mean_field(a_p, a_d, sigma=0.0, **rule)
        if np.isfinite(rho_bar):
            rho_t = float(rho_bar + (rho0 - rho_bar) * math.exp(-seconds * 1000.0 / float(tau_eff)))
        else:
            rho_t = rho0
        b = params["b"]
        network.append((1 + (b - 1) * rho_t) / (1 + (b - 1) * rho0))
    return np.array(paper), np.array(network)


# ===========================================================================
# Extra: where each rule moves a synapse, at the network parameters
# ===========================================================================


def rule_maps(net_params, rates_pre, rates_post, *, seconds=10.0, dt_ms=0.1, rng=None, ca_seconds=20.0):
    """Expected change of one synapse after ``seconds`` against pre and post rate.

    Mean-field drift for imposed, independent Poisson trains (no causal pairs),
    with the parameters of one trained network (rule_parameters.json of 3.1):
    - van Rossum (restricted pairing, k_STDP as in the networks): the drift is
      linear, w -> w* at rate k; returns the fraction of a synapse's deviation
      from w* that is left after ``seconds`` (1 = remembers, 0 = forgotten).
    - Gütig (all-to-all): the same fraction for a synapse starting at 2 w*.
    - calcium (cortical-slices fit, rho0 = 0.5, no noise as in snnlab): the
      weight after / before, from the fractions of time above the thresholds.
    ADS does not enter: it scales a cell's inputs together and is set by the
    cell's rate error, not by the pair statistics.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    vr, gu, ca = net_params["vanrossum"], net_params["gutig"], net_params["calcium"]
    w_star = net_params["w_star_us"]
    out = {k: np.zeros((len(rates_post), len(rates_pre))) for k in ("vr", "gutig", "calcium")}
    t_eval = np.array([0.0, seconds])
    for i, r_post in enumerate(rates_post):
        for j, r_pre in enumerate(rates_pre):
            # van Rossum: drift = m1 (c_p - c_d w) per step -> rate k = m1 c_d / dt_s
            m1, _ = ref.restricted_event_moments(r_pre, r_post, dt_ms, vr["tau_ms"])
            k = m1 * vr["c_d"] / (dt_ms / 1000.0)
            out["vr"][i, j] = math.exp(-k * seconds)

            # Gütig: integrate the all-to-all drift from 2 w*
            def drift(w, r_pre=r_pre, r_post=r_post):
                a, _ = ref.all_to_all_drift_diffusion(
                    w,
                    a_plus=gu["lam"] * gu["w_max_us"],
                    a_minus=gu["alpha"] * gu["lam"] * gu["w_max_us"],
                    tau_plus=gu["tau_ms"],
                    tau_minus=gu["tau_ms"],
                    w_min=0.0,
                    w_max=gu["w_max_us"],
                    mu_plus=gu["mu"],
                    mu_minus=gu["mu"],
                    rate_pre=r_pre,
                    rate_post=r_post,
                    dt=dt_ms,
                )
                return a

            w_t = ref.mean_field_trajectory(drift, 2 * w_star, t_eval)[-1]
            out["gutig"][i, j] = (w_t - w_star) / w_star
            # calcium: fractions of time above the thresholds, then the OU mean
            p = ca["params"]
            a_p, a_d = ref.calcium_fractions_poisson(
                r_pre, r_post, dt=dt_ms, duration_s=ca_seconds, rng=rng, **ref.gb_rule_params(p)
            )
            rho_bar, tau_eff, _ = ref.gb_mean_field(a_p, a_d, sigma=0.0, **ref.gb_rule_params(p))
            rho0 = ca["rho0"]
            if np.isfinite(rho_bar):
                rho_t = rho_bar + (rho0 - rho_bar) * math.exp(-seconds * 1000.0 / float(tau_eff))
            else:  # calcium never crosses a threshold: only the slow cubic drift
                rho_t = rho0
            b = p["b"]
            out["calcium"][i, j] = (1 + (b - 1) * rho_t) / (1 + (b - 1) * rho0)
    return out
