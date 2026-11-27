"""Rhythm, ISI, spectral and rate measures of a recorded stream.

The block measures are copied, not imported, from experiments/exp007/analyse.py
(dense_raster, side_peak_lag, rhythmicity, cycles, spectrum_measures,
block_measures), with Eoin's exp054 rhythmicity settings: autocorrelogram to
100 ms in 1-ms bins after a 100-ms burn-in, contrast = (lobe - trough) /
(lobe + trough), 0 = flat, 1 = sharp. ``stream_measures`` applies them per 1-s
block; ``summarise`` reduces a condition to the numbers of the scorecard.
"""

from __future__ import annotations

import numpy as np
from snnlab import analysis

ISI_EDGES_MS = np.logspace(0, np.log10(2000), 41)
SETTINGS = dict(
    dt_ms=0.1,
    rhythm_lag_ms=100.0,
    rhythm_bin_ms=1.0,
    rhythm_burn_ms=100.0,
    rhythm_band_hz=[20.0, 200.0],
    rate_bin_ms=1.0,
    cycle_min_separation_ms=3.0,
)


def dense_raster(times_ms, cells, start_ms, stop_ms, dt_ms, n_cells):
    """Binary (time, cell) raster for one block of presentations."""
    steps = int(round((stop_ms - start_ms) / dt_ms))
    raster = np.zeros((steps, n_cells), dtype=np.uint8)
    keep = (times_ms >= start_ms) & (times_ms < stop_ms)
    index = np.rint((times_ms[keep] - start_ms) / dt_ms).astype(np.int64)
    raster[np.clip(index, 0, steps - 1), cells[keep].astype(np.int64)] = 1
    return raster


def side_peak_lag(lags, ac, trough_lag):
    """Lag of the autocorrelogram's first local maximum after the trough (the period).

    Same 3-point smoothing as the contrast. None unless the peak rises above the
    independence baseline of 1 and stands clearly above the trough,
    (peak - trough)/(peak + trough) >= 0.1. Parabolic interpolation refines it.
    """
    if trough_lag is None:
        return None
    values = np.asarray(ac, dtype=float).copy()
    values[0] = values[1]
    if not np.isfinite(values).all():
        return None
    smooth = np.convolve(values, [0.25, 0.5, 0.25], mode="same")
    trough = smooth[int(np.argmin(np.abs(np.asarray(lags) - trough_lag)))]
    for i in np.flatnonzero(np.asarray(lags) > trough_lag):
        if i + 1 >= len(smooth):
            break
        if smooth[i] > 1 and smooth[i] >= smooth[i - 1] and smooth[i] > smooth[i + 1]:
            peak = smooth[i]
            if (peak - trough) / (peak + trough) < 0.1:
                return None
            left, right = smooth[i - 1], smooth[i + 1]
            curvature = left - 2 * peak + right
            shift = 0.5 * (left - right) / curvature if curvature < 0 else 0.0
            return float(lags[i] + shift * (lags[1] - lags[0]))
    return None


def rhythmicity(raster, cfg):
    """Eoin's exp054 contrast (lobe - trough)/(lobe + trough), lags, period, curve."""
    dt, lag, width = cfg["dt_ms"], cfg["rhythm_lag_ms"], cfg["rhythm_bin_ms"]
    lags, ac = analysis.spike_autocorrelogram(raster, dt, lag, width)
    iei_lags, iei = analysis.iei_histogram(
        analysis.population_event_times(raster, dt), lag, width
    )
    scalars = analysis.rhythmicity_scalars(lags, ac, iei_lags, iei, width)
    period = side_peak_lag(lags, ac, scalars["trough_lag"])
    return (
        dict(
            rhythm_contrast=scalars["contrast"],
            lobe_lag_ms=scalars["lobe_lag"],
            trough_lag_ms=scalars["trough_lag"],
            rhythm_period_ms=period,
            rhythm_frequency_hz=None if period is None else 1000.0 / period,
        ),
        np.asarray(lags, dtype=float),
        np.asarray(ac, dtype=float),
    )


def cycles(e_raster, i_raster, cfg):
    """PING cycles from I volleys: cycle rate and the E cells taking part per cycle."""
    if i_raster is None or i_raster.sum() < 2:
        return dict(cycle_rate_hz=None, participation=None, spikes_per_active_cell=None)
    dt = cfg["dt_ms"]
    bursts = analysis.detect_population_bursts(
        i_raster, dt, smoothing_ms=1.0, min_separation_ms=cfg["cycle_min_separation_ms"]
    )
    seconds = e_raster.shape[0] * dt / 1000
    if bursts["status"] != "ok" or len(bursts["peak_steps"]) < 2:
        return dict(cycle_rate_hz=0.0, participation=None, spikes_per_active_cell=None)
    edges = analysis.cycle_boundaries(
        bursts["peak_steps"], e_raster.shape[0], policy="peak_to_peak"
    )["edges"]
    counts = analysis.cycle_spike_counts(e_raster, edges)["counts"]
    active = counts > 0
    spikes = counts[active]
    return dict(
        cycle_rate_hz=float(len(bursts["peak_steps"]) / seconds),
        participation=float(active.mean()),
        spikes_per_active_cell=float(spikes.mean()) if spikes.size else None,
    )


def spectrum_measures(raster, cfg):
    trace = analysis.population_rate_trace(
        raster, cfg["dt_ms"], bin_ms=cfg["rate_bin_ms"]
    )
    spectrum = analysis.power_spectrum(
        trace["rate_hz"],
        cfg["rate_bin_ms"],
        method="welch",
        nperseg=min(256, len(trace["rate_hz"])),
        detrend="constant",
    )
    band = cfg["rhythm_band_hz"]
    peak, share = None, None
    if spectrum["status"] == "ok":
        f, power = spectrum["frequencies_hz"], spectrum["power"]
        peak = analysis.spectral_peak(f, power, band)["frequency_hz"]
        inside = analysis.band_power(f, power, band)["power"]
        total = analysis.band_power(f, power, [1.0, 1000 / (2 * cfg["rate_bin_ms"])])[
            "power"
        ]
        share = inside / total if inside is not None and total else None
    return dict(spectral_peak_hz=peak, band_power_share=share), spectrum


def block_measures(raster, cfg, burn):
    """ISI, rhythmicity and spectral measures of one population in one block."""
    dt = cfg["dt_ms"]
    isi = analysis.inter_spike_intervals(raster, dt)
    pooled = np.concatenate(isi["intervals_ms"]) if isi["intervals_ms"] else np.empty(0)
    cv = analysis.isi_cv(raster, dt, aggregation="mean")
    rhythm, lags, ac = rhythmicity(raster[burn:], cfg)
    spectral, spectrum = spectrum_measures(raster, cfg)
    measures = dict(
        rate_hz=float(raster.sum() / raster.shape[1] / (raster.shape[0] * dt / 1000)),
        active_fraction=float((raster.sum(axis=0) > 0).mean()),
        isi_median_ms=float(np.median(pooled)) if len(pooled) else None,
        isi_cv_mean=cv["aggregate"],
        isi_histogram=np.histogram(pooled, bins=ISI_EDGES_MS)[0],
        **rhythm,
        **spectral,
    )
    return measures, lags, ac, spectrum


def _number(value):
    return np.nan if value is None else float(value)


def stream_measures(result, sizes, *, block_presentations=5, cfg=None):
    """Measures of every population in every block of ``block_presentations``.

    Returns {pop: {measure: array over blocks}}, the cycle measures (PING), and the
    spectrum, autocorrelogram and ISI histogram of the first and the last block.
    """
    cfg = dict(SETTINGS, **(cfg or {}))
    dt = cfg["dt_ms"]
    presentation_ms = float(result["presentation_ms"])
    n_presentations = len(result["E_counts"])
    block_ms = block_presentations * presentation_ms
    n_blocks = n_presentations // block_presentations
    burn = int(round(cfg["rhythm_burn_ms"] / dt))
    pops = [p for p in ("E", "I") if f"{p}_time_ms" in result]
    blocks = {p: [] for p in pops}
    cycle_rows = []
    ends = {}
    for b in range(n_blocks):
        start, stop = b * block_ms, (b + 1) * block_ms
        rasters = {
            p: dense_raster(
                result[f"{p}_time_ms"], result[f"{p}_cell"], start, stop, dt, sizes[p]
            )
            for p in pops
        }
        for p in pops:
            m, lags, ac, spectrum = block_measures(rasters[p], cfg, burn)
            blocks[p].append(m)
            if b in (0, n_blocks - 1):
                ends[(p, "first" if b == 0 else "last")] = dict(
                    lags=lags,
                    ac=ac,
                    frequencies=np.asarray(spectrum.get("frequencies_hz", [])),
                    power=np.asarray(spectrum.get("power", [])),
                    isi=m["isi_histogram"],
                )
        if "I" in pops:
            cycle_rows.append(cycles(rasters["E"], rasters["I"], cfg))
    out = {}
    for p in pops:
        out[p] = {
            key: np.array([_number(m[key]) for m in blocks[p]])
            for key in blocks[p][0]
            if key != "isi_histogram"
        }
        out[p]["isi_histogram"] = np.stack([m["isi_histogram"] for m in blocks[p]])
    if cycle_rows:
        out["cycles"] = {
            key: np.array([_number(c[key]) for c in cycle_rows])
            for key in cycle_rows[0]
        }
    out["ends"] = ends
    out["block_s"] = block_ms / 1000
    return out


def presentation_rates(result, sizes):
    """Population rate (Hz) in every presentation window."""
    seconds = float(result["presentation_ms"]) / 1000
    return {
        p: result[f"{p}_counts"] / sizes[p] / seconds
        for p in ("E", "I")
        if f"{p}_counts" in result
    }


def window_spikes(result, pop, start_ms, stop_ms):
    """Times (ms, relative to start) and cells of one population in a window."""
    t = result[f"{pop}_time_ms"]
    keep = (t >= start_ms) & (t < stop_ms)
    return t[keep] - start_ms, result[f"{pop}_cell"][keep]


def summarise(measures, frozen_measures, result, frozen_result, sizes, acc=None):
    """The scorecard numbers of one condition, against the frozen run.

    "last" is the last block (the last second). Ratios and differences are
    plastic minus (or over) frozen in the same block, so input noise cancels.
    """
    row = {}
    for p in ("E", "I"):
        if p not in measures:
            continue
        m, f = measures[p], frozen_measures[p]
        row[f"{p}_rate_last"] = float(m["rate_hz"][-1])
        row[f"{p}_rate_ratio"] = float(m["rate_hz"][-1] / f["rate_hz"][-1])
        row[f"{p}_active_last"] = float(m["active_fraction"][-1])
        row[f"{p}_isi_cv_last"] = float(m["isi_cv_mean"][-1])
        row[f"{p}_isi_cv_change"] = float(m["isi_cv_mean"][-1] - f["isi_cv_mean"][-1])
        row[f"{p}_isi_median_last"] = float(m["isi_median_ms"][-1])
        row[f"{p}_contrast_last"] = float(m["rhythm_contrast"][-1])
        row[f"{p}_contrast_change"] = float(
            m["rhythm_contrast"][-1] - f["rhythm_contrast"][-1]
        )
        row[f"{p}_rhythm_hz_last"] = float(m["rhythm_frequency_hz"][-1])
        row[f"{p}_rhythm_hz_change"] = float(
            m["rhythm_frequency_hz"][-1] - f["rhythm_frequency_hz"][-1]
        )
        row[f"{p}_peak_hz_last"] = float(m["spectral_peak_hz"][-1])
    if "cycles" in measures:
        row["cycle_rate_last"] = float(measures["cycles"]["cycle_rate_hz"][-1])
        row["participation_last"] = float(measures["cycles"]["participation"][-1])
    if "w_rel_abs_change" in result:
        row["w_rel_abs_change"] = float(result["w_rel_abs_change"][-1])
        row["w_rel_net_change"] = float(result["w_rel_net_change"][-1])
        row["w_correlation"] = float(result["w_correlation"][-1])
        row["w_created"] = float(result["w_created"][-1])
        row["w_mean_existing_ratio"] = float(
            result["w_mean_existing"][-1] / result["w_mean_existing"][0]
        )
    online = result["scores"].argmax(axis=1) == result["labels"]
    frozen_online = frozen_result["scores"].argmax(axis=1) == frozen_result["labels"]
    row["online_correct"] = float(online.mean())
    row["online_correct_frozen"] = float(frozen_online.mean())
    row["online_correct_last_half"] = float(online[len(online) // 2 :].mean())
    if acc is not None:
        row.update(acc)
    row["killed"] = bool(row["E_rate_ratio"] < 0.5)
    row["blown_up"] = bool(row["E_rate_ratio"] > 2.0)
    return row
