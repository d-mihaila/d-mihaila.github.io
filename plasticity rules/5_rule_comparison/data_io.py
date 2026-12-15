"""Part 5 — loading and saving: the trained networks, MNIST, and every run's records.

Everything part 5 reads or writes goes through here, so the other files never build a path.

Reads
    the trained X -> E weights      exp022's rate-penalty cells (ping__rt25hz__seed42,
                                    coba__rt25hz__seed42, final epoch). From the export in
                                    data/exp022-rate_penalty_training/ when torch is installed,
                                    otherwise from part 4's record (w_0s), which part 7 checked to be
                                    bit-identical to it.
                                    COBA + inhibition (coba_inh, 15 Dec 2026): exp171's 25-Hz student,
                                    data/5_rule_comparison/networks/coba_inh__rt25hz__seed42.npz
                                    (networks.unpack_exp171); its ADS goals come from part 5's own frozen
                                    run (0-50 s), since parts 4 and 7 never ran it.
    the networks' protocol          dt, presentation, input rate, synaptic time constants
                                    (cell-configurations.json) and the E cell's constants
    MNIST (official test set)       snnlab's loader when snnlab is installed; otherwise the local copy
                                    data/5_rule_comparison/mnist/mnist_test.npz (made from the original
                                    idx files by ``mnist_from_idx``; checked against snnlab's by
                                    ``check_mnist_against_snnlab``)
    part 4 and part 7's records     weights, spike times and cells, counts per presentation, ADS goals,
                                    summaries (data/4_rule_comparison/)
Writes
    npz + json pairs (atomically), weight records, figures (5_rule_comparison/results/)

Only NumPy is needed. torch and snnlab are used if present, never required here.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent  # plasticity rules/5_rule_comparison
FOLDER = HERE.parent  # plasticity rules
COMMON = FOLDER / "common"
PART4_CODE = FOLDER / "4_rule_comparison"
DATA = FOLDER / "data" / "5_rule_comparison"  # generated, ignored by Git
RESULTS = HERE / "results"  # figures, kept by Git
DATA4 = FOLDER / "data" / "4_rule_comparison"
PART4_WEIGHTS = DATA4 / "4_long" / "weights" / "ten_digits"  # <net>__<variant>.npz: w_0s, w_10s, w_50s
PART4_CACHE = DATA4 / "4_long" / "cache" / "ten_digits"  # <net>/<condition>.npz: full 0-50 s runs
PART7 = DATA4 / "7_steady"  # <net>.npz/.json summaries, weights/, cache/full/<net>/<cond>__<a>-<b>s.npz
EXPORT = FOLDER / "data" / "exp022-rate_penalty_training"
MNIST_CACHE = DATA / "mnist" / "mnist_test.npz"

NETWORKS = ("ping", "coba", "coba_inh")
LABELS = {"ping": "PING", "coba": "COBA", "coba_inh": "COBA + inhibition"}
CELLS = {"ping": "ping__rt25hz__seed42", "coba": "coba__rt25hz__seed42"}  # exp022's cells (coba_inh: below)
COBA_INH_CELL = "coba_inh__rt25hz__seed42"
COBA_INH_NPZ = DATA / "networks" / f"{COBA_INH_CELL}.npz"  # networks.unpack_exp171()
PART5_FROZEN_FIRST = DATA / "runs" / "cache" / "full" / "{network}" / "frozen__0-50s.npz"  # run_plasticity's
N_INPUT, N_E, N_I = 784, 1024, 256
SIZES = {"E": N_E, "I": N_I}

# The E cell of both networks: snnlab's COBA_LIF as authored in common/trained_networks.protocol.
# snnlab's kernel fixes E_L = -65, E_exc = 0 and E_inh = -80 mV (common/snn_tools.coba_lif). The
# refractory period (3 ms, snnlab's default, common/ping_tools.py) does not matter for a first spike.
E_CELL = dict(capacitance_nf=1.0, leak_us=0.05, tau_mem_ms=20.0, resting_mv=-65.0, threshold_mv=-50.0,
              reset_mv=-65.0, exc_reversal_mv=0.0, inh_reversal_mv=-80.0, refractory_ms=3.0)


# ---------------------------------------------------------------------------
# The networks
# ---------------------------------------------------------------------------


def load_protocol(network="ping"):
    """The simulation settings of a trained network (exp022's cell configuration; coba_inh: COBA's, exp171's
    recipe, with no I cells and the artificial inhibition's GABA time constant, also 6 ms)."""
    if network == "coba_inh":
        return dict(load_protocol("coba"), network=network, cell=COBA_INH_CELL)
    conf = json.loads((EXPORT / "cell-configurations.json").read_text())[CELLS[network]]
    contract = conf["campaign_resolved_parameters"]["scientific_contract"]
    dyn = contract["dynamics"]
    return dict(
        network=network,
        cell=CELLS[network],
        dt_ms=float(conf["dt"]),
        presentation_ms=float(dyn["presentation_duration_ms"]),
        input_rate_hz=float(conf["input_rate"]),  # the rate of a pixel of intensity 1 (Poisson)
        tau_ampa_ms=float(conf["tau_ampa_ms"]),
        tau_gaba_ms=float(conf["tau_gaba_ms"]),
        n_input=N_INPUT,
        n_e=N_E,
        n_i=N_I if network == "ping" else 0,
        e_cell=dict(E_CELL),
    )


def load_trained_weights(network, *, source="auto"):
    """The trained X -> E matrix, float64 [784 inputs, 1024 E cells] in uS (runtime layout).

    source: "export" (needs torch), "part4" (part 4's record) or "auto" (export if torch imports).
    Negative entries are clipped to 0, as the networks do (Dale's law). coba_inh: its npz (NumPy only).
    """
    if network == "coba_inh":
        with np.load(COBA_INH_NPZ) as d:
            return np.clip(d["input_to_E"].astype(np.float64), 0, None)
    if source in ("auto", "export"):
        try:
            import torch

            path = EXPORT / "weights" / CELLS[network] / "weights_final.pth"
            state = torch.load(path, map_location="cpu", weights_only=True)
            return state["W_ff.0"].clamp_min(0).double().numpy()
        except ImportError:
            if source == "export":
                raise
    with np.load(PART4_WEIGHTS / f"{network}__vr.npz") as d:
        return d["w_0s"].astype(np.float64)


def weights_sha(w):
    """A short fingerprint of a weight matrix (float32 bytes)."""
    return hashlib.sha256(np.ascontiguousarray(w, dtype=np.float32).tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# MNIST
# ---------------------------------------------------------------------------


def mnist_from_idx(folder):
    """The official test set from the original idx files (t10k-*.gz) in ``folder``.

    Returns (pixels uint8 [10000, 784], labels uint8 [10000], sha256 of the two files)."""
    folder = Path(folder)
    out, sha = {}, {}
    for name, magic, offset in (("t10k-images-idx3-ubyte.gz", 2051, 16), ("t10k-labels-idx1-ubyte.gz", 2049, 8)):
        path = folder / name
        sha[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with gzip.open(path) as f:
            raw = f.read()
        if int.from_bytes(raw[:4], "big") != magic:
            raise ValueError(f"{path} is not an idx file")
        out[name] = np.frombuffer(raw, np.uint8, offset=offset)
    pixels = out["t10k-images-idx3-ubyte.gz"].reshape(-1, N_INPUT)
    labels = out["t10k-labels-idx1-ubyte.gz"]
    if pixels.shape[0] != 10000 or labels.shape[0] != 10000:
        raise ValueError("expected the 10,000-image official test set")
    return pixels, labels, sha


def save_mnist_cache(pixels_uint8, labels, source):
    """Keep a local copy of the test set (uint8) so the calibration runs without snnlab."""
    MNIST_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MNIST_CACHE, pixels=np.asarray(pixels_uint8, np.uint8), labels=np.asarray(labels, np.uint8))
    MNIST_CACHE.with_suffix(".json").write_text(json.dumps(dict(source=source, saved=time.strftime("%Y-%m-%d %H:%M:%S")),
                                                           indent=1))


def load_mnist(*, prefer="auto"):
    """Official MNIST test set: pixels float32 [10000, 784] in [0, 1], labels [10000].

    prefer: "cache" (the local copy), "snnlab" (the networks' own loader) or "auto" (the local copy
    if it exists, else snnlab's, which is then saved as the local copy).
    """
    if prefer in ("auto", "cache") and MNIST_CACHE.exists():
        with np.load(MNIST_CACHE) as d:
            return d["pixels"].astype(np.float32) / 255.0, d["labels"].astype(np.int64)
    if prefer == "cache":
        raise FileNotFoundError(f"{MNIST_CACHE} does not exist (make it with mnist_from_idx + save_mnist_cache)")
    import sys

    sys.path.insert(0, str(COMMON))
    import trained_networks as tn  # needs snnlab

    pixels, labels = tn.load_mnist()
    save_mnist_cache(np.rint(pixels * 255).astype(np.uint8), labels, "snnlab sim.load_dataset('mnist', test)")
    return pixels, np.asarray(labels, np.int64)


def check_mnist_against_snnlab():
    """Largest |difference| between the local copy and snnlab's loader (needs snnlab)."""
    import sys

    sys.path.insert(0, str(COMMON))
    import trained_networks as tn

    ref_pixels, ref_labels = tn.load_mnist()
    pixels, labels = load_mnist(prefer="cache")
    return float(np.abs(ref_pixels - pixels).max()), bool(np.array_equal(ref_labels, labels))


def pixel_rates(pixels, input_rate_hz):
    """Poisson rate (Hz) of every input for every image: input_rate x pixel intensity."""
    return input_rate_hz * np.asarray(pixels, dtype=np.float64)


# ---------------------------------------------------------------------------
# Part 4 and part 7's records
# ---------------------------------------------------------------------------


def load_ads_goals(network):
    """Each E cell's rate (Hz) in the frozen network's first 50 s: ADS's goals in parts 4-7.

    coba_inh: from part 5's own frozen run, its first segment (0-50 s; the same stream and input spikes as part 4's
    0-50 s); run_plasticity.py makes it before any plastic run (prepare)."""
    if network == "coba_inh":
        path = Path(str(PART5_FROZEN_FIRST).format(network=network))
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: the frozen COBA + inhibition network's first 50 s sets its "
                                    "goals; run run_plasticity.py --prepare --networks coba_inh first")
        with np.load(path) as d:
            counts = d["per_cell_E"].astype(np.float64)
            seconds = len(counts) * float(d["presentation_ms"]) / 1000
        if abs(seconds - 50.0) > 1e-9:
            raise ValueError(f"{path} holds {seconds:g} s, not 50 s")
        return counts.sum(axis=0) / seconds
    path = PART7 / f"{network}.npz"
    if path.exists():
        with np.load(path) as d:
            return d["goals_hz"].astype(np.float64)
    with np.load(PART4_CACHE / network / "frozen.npz") as d:
        counts = d["per_cell_E"].astype(np.float64)
        seconds = len(counts) * float(d["presentation_ms"]) / 1000
    return counts.sum(axis=0) / seconds


def load_ping_cycle_lengths(variant="frozen"):
    """PING's gamma cycles in part 7's runs (run_final_steady.py): the time (ms) from one I burst to the
    next, for every cycle (I spikes < 0.5 ms apart: one volley; volleys < 4 ms apart: one burst = one
    cycle; cycles with >= 20 E spikes). The frozen network: 0-300 s."""
    with np.load(DATA4 / "final" / "steady_volleys_ping.npz") as d:
        return d[f"{variant}__cycle_length_ms"].astype(np.float64)


def load_part7_summary(network):
    """Part 7's stitched record of one network: (arrays, meta). Keys '<variant>__<quantity>'."""
    with np.load(PART7 / f"{network}.npz") as d:
        arrays = {k: d[k] for k in d.files}
    return arrays, json.loads((PART7 / f"{network}.json").read_text())


def load_part7_weights(network, variant):
    """Part 7's kept X -> E matrices of one variant: {'w_0s': ..., 'w_25s': ..., ...} (float32, uS)."""
    with np.load(PART7 / "weights" / f"{network}__{variant}.npz") as d:
        return {k: d[k] for k in d.files}


def load_run(path):
    """One saved run or segment (trained_networks.run_stream's record) as a dict of arrays.

    Keys: E_time_ms, E_cell, E_counts (and I_*), per_cell_E [presentations, 1024], scores,
    images, labels, input_sha, w_snapshot_<b> (X -> E after b presentations), snapshot_at,
    w_<summary> per presentation, sensor_hz (ADS), wall_s, ms_per_step."""
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def spikes(run, pop="E", start_ms=None, stop_ms=None):
    """Spike times (ms from the start of the run) and cells of one population, optionally in a window."""
    t = run[f"{pop}_time_ms"].astype(np.float64)
    c = run[f"{pop}_cell"].astype(np.int64)
    keep = np.ones(t.size, bool)
    if start_ms is not None:
        keep &= t >= start_ms
    if stop_ms is not None:
        keep &= t < stop_ms
    return t[keep], c[keep]


def snapshot(run, presentation):
    """The X -> E matrix after ``presentation`` presentations of a run (float64, uS)."""
    return run[f"w_snapshot_{int(presentation):03d}"].astype(np.float64)


def cell_rates(run, presentation_ms=None):
    """Every E cell's rate (Hz) over a whole run."""
    pres_s = float(run["presentation_ms"] if presentation_ms is None else presentation_ms) / 1000
    counts = run["per_cell_E"].astype(np.float64)
    return counts.sum(axis=0) / (len(counts) * pres_s)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    write(tmp)
    os.replace(tmp, path)
    return path


def save_npz_json(path, arrays, meta=None):
    """arrays -> <path>.npz (compressed) and meta -> <path>.json, each written atomically."""
    path = Path(path).with_suffix(".npz")
    _atomic(path, lambda p: np.savez_compressed(p, **arrays))
    if meta is not None:
        meta = dict(meta, saved=time.strftime("%Y-%m-%d %H:%M:%S"))
        _atomic(path.with_suffix(".json"), lambda p: p.write_text(json.dumps(meta, indent=1, default=_jsonable)))
    return path


def load_npz_json(path):
    path = Path(path).with_suffix(".npz")
    with np.load(path, allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files}
    meta_path = path.with_suffix(".json")
    return arrays, (json.loads(meta_path.read_text()) if meta_path.exists() else {})


def save_weights(path, weights_by_s):
    """{seconds: matrix} -> one npz with keys w_<s>s (float32 [784, 1024], uS)."""
    arrays = {f"w_{s:g}s": np.asarray(w, dtype=np.float32) for s, w in sorted(weights_by_s.items())}
    return _atomic(Path(path).with_suffix(".npz"), lambda p: np.savez_compressed(p, **arrays))


def save_json(path, data):
    return _atomic(Path(path), lambda p: p.write_text(json.dumps(data, indent=1, default=_jsonable)))


def save_figure(fig, name, folder="calibration"):
    """A figure as PNG under 5_rule_comparison/results/<folder>/."""
    out = RESULTS / folder
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", dpi=160)
    return path


def _jsonable(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    return str(x)
