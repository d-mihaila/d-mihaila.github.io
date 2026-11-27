"""PING and COBA networks and their measures, for the plasticity notebooks.

The cells are Pinglab's canonical conductance LIFs, i.e. snnlab's COBA_LIF
defaults: E has tau 20 ms, C 1 nF, g_L 0.05 uS, refractory 3 ms; I has tau 5 ms,
C 0.5 nF, g_L 0.1 uS, refractory 1.5 ms; rest and reset -65 mV, threshold -50 mV,
reversal 0 / -80 mV. Synapses: AMPA 2 ms, GABA 6 ms; E->I and I->E have one
step of delay.

The default sizes and conductances are the small PING that was tested on
2026-11-10 (codebase map): 200 Poisson inputs at 50 Hz, 400 E, 100 I; total
conductance per target cell 0.3 uS (input), 0.25 uS (E->I), 0.8 uS (I->E),
weight CV 0.5. It gave a 31 Hz rhythm with E at 23 Hz and I at 30 Hz.

Projection names follow experiments/exp001 ("input_to_E", "E_to_I", "I_to_E",
prefixed by the copy's tag), so trained exp022 matrices can later replace the
random ones through the same checkpoint mechanism.
"""

from __future__ import annotations

import numpy as np
from snnlab import lang

TESTED = dict(
    n_input=200,
    n_e=400,
    n_i=100,
    input_rate_hz=50.0,
    total_input_us=0.3,
    total_ei_us=0.25,
    total_ie_us=0.8,
    weight_cv=0.5,
    tau_ampa_ms=2.0,
    tau_gaba_ms=6.0,
)
SMALL = dict(TESTED, n_input=100, n_e=200, n_i=50)


def e_cell():
    return lang.COBA_LIF(tau_mem=20 * lang.ms)


def i_cell():
    return lang.COBA_LIF(tau_mem=5 * lang.ms)


def mean_weights(cfg):
    """Mean weight per synapse (uS) of each projection: total per target / fan-in."""
    return dict(
        input_to_E=cfg["total_input_us"] / cfg["n_input"],
        E_to_I=cfg["total_ei_us"] / cfg["n_e"],
        I_to_E=cfg["total_ie_us"] / cfg["n_i"],
    )


def initial_weights(cfg, rng):
    """Random matrices in snnlab's runtime layout [n_source, n_target], CV as cfg."""
    means = mean_weights(cfg)
    shapes = dict(
        input_to_E=(cfg["n_input"], cfg["n_e"]),
        E_to_I=(cfg["n_e"], cfg["n_i"]),
        I_to_E=(cfg["n_i"], cfg["n_e"]),
    )
    return {
        name: np.clip(
            rng.normal(means[name], cfg["weight_cv"] * means[name], shapes[name]),
            0.0,
            None,
        )
        for name in shapes
    }


def add_copy(net, cfg, *, tag, inputs, dt_ms, loop=True):
    """Add one network copy: <tag>_E (and <tag>_I if loop) driven by ``inputs``.

    loop=True is PING (X -> E <-> I). loop=False is COBA (X -> E, no I), as in
    exp001, where the COBA checkpoint has zero E-I weights. Weights start as
    placeholders; write the real matrices with ``checkpoint_weights``.
    """
    exc = lang.AMPA(tau=cfg["tau_ampa_ms"] * lang.ms)
    E = net.population(f"{tag}_E", size=cfg["n_e"], neuron=e_cell())
    common = dict(
        weight=lang.Constant(0.0),
        initialization_scaling="direct",
        constraint=lang.NonNegative(),
    )
    net.connect(
        inputs,
        E.excitatory,
        name=f"{tag}_input_to_E",
        synapse=exc,
        delay=0 * lang.ms,
        **common,
    )
    pops = {"E": E}
    if loop:
        I = net.population(f"{tag}_I", size=cfg["n_i"], neuron=i_cell())
        net.connect(
            E.spikes,
            I.excitatory,
            name=f"{tag}_E_to_I",
            synapse=exc,
            delay=dt_ms * lang.ms,
            connection="recurrent",
            **common,
        )
        net.connect(
            I.spikes,
            E.inhibitory,
            name=f"{tag}_I_to_E",
            synapse=lang.GABA(tau=cfg["tau_gaba_ms"] * lang.ms),
            delay=dt_ms * lang.ms,
            connection="recurrent",
            **common,
        )
        pops["I"] = I
    for key, pop in pops.items():
        net.output(
            f"{tag}_{key}_count",
            lang.reduce(
                pop.spikes, operation="sum", over="time", name=f"{tag}_{key}_counts"
            ),
        )
    return pops


def checkpoint_weights(tag, weights, *, loop=True, input_scale=1.0):
    """Native parameter names -> matrices for one copy (input weights scaled)."""
    out = {f"{tag}_input_to_E.weight": weights["input_to_E"] * input_scale}
    if loop:
        out[f"{tag}_E_to_I.weight"] = weights["E_to_I"]
        out[f"{tag}_I_to_E.weight"] = weights["I_to_E"]
    return out


# ---------------------------------------------------------------------------
# Measures of one chunk of a population raster (boolean [steps, cells])
# ---------------------------------------------------------------------------


def rate_hz(spikes, dt_ms):
    return spikes.sum() / (spikes.shape[1] * spikes.shape[0] * dt_ms / 1000.0)


def spectral_peak(spikes, dt_ms, band=(20.0, 200.0)):
    """Peak frequency and its share of 20-200 Hz power, from the population rate."""
    import plasticity_reference as ref

    freq, power = ref.population_spectrum(spikes, dt_ms, bin_ms=1.0, segment_s=0.5)
    sel = (freq >= band[0]) & (freq <= band[1])
    if not sel.any() or power[sel].sum() == 0:
        return float("nan"), float("nan")
    peak = float(freq[sel][np.argmax(power[sel])])
    share = float(power[sel].sum() / power[freq > 0].sum())
    return peak, share


def contrast(spikes, dt_ms):
    """Rhythmicity contrast (lobe - trough)/(lobe + trough) from snnlab.analysis."""
    from snnlab import analysis

    out = analysis.rhythmicity_metrics(spikes, dt_ms, max_lag_ms=100.0, bin_ms=1.0)
    value = out.get("contrast")
    return float(value) if value is not None else 0.0


def raster_points(spikes, start_step, dt_ms, max_cells=None):
    """(time ms, cell) of a chunk's spikes, optionally for the first max_cells cells."""
    steps, cells = np.nonzero(spikes if max_cells is None else spikes[:, :max_cells])
    return (start_step + steps) * dt_ms, cells
