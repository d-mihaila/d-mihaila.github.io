"""The trained exp022 PING and COBA networks, for the notebooks of section 3.

Copied, not imported (the repository's rules forbid importing another
experiment's code), from
- experiments/exp007/compute.py: load_cell, load_source, write_checkpoint, encode,
  run_condition (the per-presentation trajectory);
- experiments/exp007/recipe.py: author_network, test_sample_indices, stream_pool;
- experiments/exp002/compute.py: accuracy.
The bank is read straight from ``.pingstore/runs/exp022-r039-compute`` (no
Pingstore code), with the same SHA-256 and shape checks as exp007.

Networks: exp022's rate-matched TR02 pair (25 Hz activity ceiling, seed 42), as in
exp002-exp007. PING is X -> E <-> I, E -> readout; COBA is X -> E -> readout (its
E-I weights are zero, so it is authored without I). Only X -> E (``input_to_E``)
is plastic. dt = 0.1 ms; one presentation = 200 ms = 2000 steps.

COBA + inhibition (15 Dec 2026; ``coba_inh``): exp171's 25-Hz student, the COBA network fine-tuned with artificial,
PING-calibrated Poisson inhibition: X -> E <- U, E -> readout, U one private input channel per E cell through a frozen
one-to-one GABA projection (weight 1 uS). Weights from data/5_rule_comparison/networks/coba_inh__rt25hz__seed42.npz
(5_rule_comparison/networks.unpack_exp171), the protocol of the COBA cell above, refractory timing "legacy_coba" (as
exp171 trained it). The inhibition of every presentation comes from the trained PING network on the same input
(common/artificial_inhibition.py). Only X -> E is plastic here too.

Conditions (``CONDITIONS``) and the rule parameters (``rule_parameters``) are
explained in notebook 3.1.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import torch
from snnlab import lang, sim
from snnlab.plasticity import Plasticity

import artificial_inhibition as ai
import calcium_rule
import network_rules as nr
import plasticity_reference as ref

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent  # plasticity rules
REPO = HERE.parent.parent
BANK = REPO / ".pingstore" / "runs" / "exp022-r039-compute"
CELLS = {"ping": "ping__rt25hz__seed42", "coba": "coba__rt25hz__seed42"}
LABELS = {"ping": "PING", "coba": "COBA", "coba_inh": "COBA + inhibition"}
# COBA + inhibition (exp171's 25-Hz student; 5_rule_comparison/networks.py unpacked it from data/tensors.npz)
COBA_INH = dict(cell="coba_inh__rt25hz__seed42", protocol_from="coba", refractory_timing="legacy_coba",
                weights=FOLDER / "data" / "5_rule_comparison" / "networks" / "coba_inh__rt25hz__seed42.npz",
                teacher_cache=FOLDER / "data" / "5_rule_comparison" / "networks" / "coba_inh_teacher")
COBA_INH_EVAL_BATCH = 16  # images simulated together in a test (the drive is still made 64 at a time)
PLASTIC = "input_to_E"
KEY = PLASTIC + ".weight"
# Native parameter name -> exp022 checkpoint matrix (stored source-to-target).
MAPPING = {
    "input_to_E.weight": "W_ff.0",
    "readout_projection.weight": "W_ff.1",
    "E_to_I.weight": "W_ei.1",
    "I_to_E.weight": "W_ie.1",
}
SHAPES = {
    "W_ff.0": (784, 1024),
    "W_ff.1": (1024, 10),
    "W_ei.1": (1024, 256),
    "W_ie.1": (256, 1024),
    "W_ee.1": (1024, 1024),
    "W_ii.1": (256, 256),
}
PERFORMANCE = dict(compile_mode=None, precision="highest", projection_mode="fast")
SEED = 42
# exp006/exp007's seeds: the same image of a digit and the same Poisson spikes.
STREAM_SEED = 181002
ENCODER_SEED = 181003
ACCURACY_SAMPLE_SEED = 42
ACCURACY_ENCODER_SEED = 20260415  # exp002


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_cell(cell):
    """Validate one pinned exp022 cell; return its config, timing, spec and weights."""
    conf = json.loads((BANK / "export" / cell / "config.json").read_text())
    details = json.loads((BANK / "details.json").read_text())
    provenance = details["bank_reuse"]["diagnostic_provenance"][cell]
    pin = provenance["checkpoint"]
    path = BANK / "export" / cell / pin["filename"]
    if (
        pin["role"] != "final_epoch"
        or pin["epoch"] != conf["epochs"]
        or _sha256(path) != pin["sha256"]
    ):
        raise ValueError(f"Source checkpoint provenance mismatch: {cell}")
    expected = dict(
        seed=SEED,
        n_hidden=1024,
        n_inh=256,
        n_in=784,
        n_out=10,
        readout_mode="mem-mean",
        dales_law=True,
    )
    if any(conf.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{cell} does not have the expected architecture")
    if conf.get("ei_strength") not in (0.0, 1.0):
        raise ValueError(f"{cell}: unsupported E-I strength")
    diagnostic = provenance["execution_records"]["config.json"]
    if diagnostic["refractory_policy"] != "exact" or diagnostic["dt"] != conf["dt"]:
        raise ValueError(f"Unsupported diagnostic timing: {cell}")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if set(weights) != set(SHAPES):
        raise ValueError(f"Unexpected checkpoint matrices: {cell}")
    for key, shape in SHAPES.items():
        value = weights[key]
        if tuple(value.shape) != shape or not torch.isfinite(value).all():
            raise ValueError(f"Invalid weights {key}: {cell}")
    architecture = "ping" if conf["ei_strength"] == 1.0 else "coba"
    metrics_path = BANK / "export" / cell / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    spec = dict(
        cell=cell,
        architecture=architecture,
        tau_gaba_ms=conf["tau_gaba_ms"],
        rate_ceiling_hz=conf.get("fr_reg_upper_target_hz"),
        training_images=conf["max_samples"],
        trained_validation_accuracy=metrics.get("best_acc"),
        trained_end=metrics.get("end", {}),
        checkpoint_sha256=pin["sha256"],
    )
    return conf, diagnostic, spec, {k: v.clamp_min(0) for k, v in weights.items()}


def protocol(conf, diagnostic):
    """Shared simulation settings (exp007's load_source)."""
    proto = dict(
        dt_ms=conf["dt"],
        steps=diagnostic["duration_steps"],
        presentation_ms=diagnostic["duration_steps"] * conf["dt"],
        n_input=conf["n_in"],
        n_e=conf["n_hidden"],
        n_i=conf["n_inh"],
        n_output=conf["n_out"],
        input_rate_hz=conf["input_rate"],
        tau_ampa_ms=conf["tau_ampa_ms"],
        readout_tau_ms=2.0,
        readout_threshold=1.0,
        surrogate_slope=conf["surrogate_slope"],
    )
    proto["neurons"] = {}
    for name, c, leak, ref_key in (
        ("E", 1.0, 0.05, "refractory_e_ms"),
        ("I", 0.5, 0.1, "refractory_i_ms"),
    ):
        proto["neurons"][name] = dict(
            tau_mem_ms=c / leak,
            capacitance_nf=c,
            leak_us=leak,
            resting_mv=-65.0,
            threshold_mv=-50.0,
            reset_mv=-65.0,
            initial_voltage_mv=-65.0,
            refractory_ms=diagnostic[ref_key],
        )
    return proto


def populations(architecture):
    return ("E", "I") if architecture == "ping" else ("E",)  # coba and coba_inh: E only


def author_network(proto, spec, name):
    """Native network (exp007's recipe). PING: X->E<->I, E->R. COBA: X->E, E->R."""
    net = lang.Network(name, dt=proto["dt_ms"] * lang.ms)
    drive = net.input(
        "drive",
        shape=("time", "batch", proto["n_input"]),
        signal_type="spikes",
        unit="spike",
    )
    pops = {}
    for pop in populations(spec["architecture"]):
        neuron = dict(proto["neurons"][pop])
        neuron["tau_mem"] = neuron.pop("tau_mem_ms") * lang.ms
        neuron["refractory"] = neuron.pop("refractory_ms") * lang.ms
        size = proto["n_e"] if pop == "E" else proto["n_i"]
        pops[pop] = net.population(pop, size=size, neuron=lang.COBA_LIF(**neuron))

    def connect(pname, src, dst, tau, inhibitory=False, recurrent=False):
        net.connect(
            src,
            dst,
            name=pname,
            synapse=(lang.GABA if inhibitory else lang.AMPA)(tau=tau * lang.ms),
            weight=lang.Constant(0),
            initialization_scaling="direct",
            constraint=lang.NonNegative(),
            delay=(proto["dt_ms"] if recurrent else 0) * lang.ms,
            **({"connection": "recurrent"} if recurrent else {}),
        )

    connect("input_to_E", drive, pops["E"].excitatory, proto["tau_ampa_ms"])
    if spec["architecture"] == "coba_inh":
        # the artificial inhibition: one continuous channel per E cell (u_j[t] in uS, artificial_inhibition.py),
        # one-to-one onto E's GABA conductance (weight 1 uS, frozen), in the same step: g[t] = a g[t-1] + u[t]
        inhibition = net.input("inhibition", shape=("time", "batch", proto["n_e"]), signal_type="continuous", unit="1")
        net.connect(
            inhibition,
            pops["E"].inhibitory,
            name="artificial_to_E",
            synapse=lang.GABA(tau=spec["tau_gaba_ms"] * lang.ms),
            weight=lang.Constant(0),
            initialization_scaling="direct",
            constraint=lang.NonNegative(),
            delay=0 * lang.ms,
            connectivity=lang.OneToOne(),
        )
    if spec["architecture"] == "ping":
        connect(
            "E_to_I",
            pops["E"].spikes,
            pops["I"].excitatory,
            proto["tau_ampa_ms"],
            recurrent=True,
        )
        connect(
            "I_to_E",
            pops["I"].spikes,
            pops["E"].inhibitory,
            spec["tau_gaba_ms"],
            inhibitory=True,
            recurrent=True,
        )
    readout = net.population(
        "readout",
        size=proto["n_output"],
        spiking=True,
        neuron=lang.LeakyIntegrator(
            tau=proto["readout_tau_ms"] * lang.ms,
            soft_reset_threshold=proto["readout_threshold"],
            initial_voltage=0,
            surrogate_slope=proto["surrogate_slope"],
        ),
    )
    net.connect(
        pops["E"].spikes,
        readout.excitatory,
        name="readout_projection",
        synapse=lang.LeakyIntegrator(tau=proto["readout_tau_ms"] * lang.ms),
        weight=lang.Constant(0),
        initialization_scaling="direct",
        constraint=lang.NonNegative(),
    )
    net.output(
        "class_scores",
        lang.reduce(
            readout.pre_reset_voltage,
            operation="mean",
            over="time",
            name="mean_class_scores",
        ),
    )
    # readout spikes per class over the presentation (15 Dec 2026): for the classification confidence; the decision
    # itself stays the time mean of the pre-reset voltage ("class_scores", exp022's mem-mean readout)
    net.output(
        "readout_count",
        lang.reduce(readout.spikes, operation="sum", over="time", name="readout_counts"),
    )
    for pop in pops:
        net.output(
            pop + "_count",
            lang.reduce(
                pops[pop].spikes, operation="sum", over="time", name=pop + "_counts"
            ),
        )
    return lang.compile(net, refractory_timing=spec.get("refractory_timing", "following_steps"))


def write_checkpoint(bundle, parameters, path):
    """A state dict with the trained (or changed) weights in place."""
    built = sim.build(
        bundle=bundle,
        device="cpu",
        seed=SEED,
        performance=sim.Performance(**PERFORMANCE),
    )
    with torch.no_grad():
        for name, value in parameters.items():
            parameter = built.model.parameter_map()[name]
            if parameter.shape != value.shape:
                raise ValueError(f"Unexpected native parameter orientation: {name}")
            parameter.copy_(value)
    path = Path(path)
    # 16 Dec 2026: in a SLURM job, the checkpoint goes to the job's node-local disk. Every job rewrote the same files
    # in the shared scratch folder, and on the cluster's network filesystem a job reading one while another replaced
    # it failed with "Stale file handle". The file name is kept (torch.save's content depends on it); cache keys use
    # the network's pinned fingerprint, never this path. Outside SLURM (the laptop): unchanged.
    private = (os.environ.get("LOCALSCRATCH") or os.environ.get("TMPDIR")) if os.environ.get("SLURM_JOB_ID") else None
    if private:
        path = Path(private) / f"checkpoints_{os.environ['SLURM_JOB_ID']}" / path.name
    path.parent.mkdir(parents=True, exist_ok=True)  # 15 Dec 2026: a fresh cache folder (a new mode, a cluster copy)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(built.model.state_dict(), tmp)
    os.replace(tmp, path)  # atomic: parallel workers never read a half-written file
    return path


@dataclass
class TrainedNetwork:
    """One trained network, authored natively, with its checkpoint on disk."""

    name: str
    spec: dict
    proto: dict
    parameters: dict  # native name -> torch tensor (runtime layout)
    bundle: object
    checkpoint: Path
    pops: tuple = field(default_factory=tuple)
    inhibition: object = None  # artificial_inhibition.ArtificialInhibition (COBA + inhibition only)

    @property
    def label(self):
        return LABELS.get(self.name, self.name)

    @property
    def w_in(self):
        """The plastic matrix X -> E as float64 numpy [784, 1024]."""
        return self.parameters[KEY].numpy().astype(np.float64)

    def matrices(self):
        """Every trained matrix as numpy (native names)."""
        return {k: v.numpy().astype(np.float64) for k, v in self.parameters.items()}


def load_coba_inh(scratch, teacher=None):
    """COBA + inhibition: exp171's student weights, the COBA cell's protocol, the PING teacher.

    teacher: the trained PING network (loaded here if not given). The spec's checkpoint_sha256 is a fingerprint of
    the weights, the protocol, the refractory timing and the inhibition's method and teacher (it enters every key)."""
    conf, diagnostic, _, _ = load_cell(CELLS[COBA_INH["protocol_from"]])
    proto = protocol(conf, diagnostic)
    path = Path(COBA_INH["weights"])
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: make it with 5_rule_comparison/networks.unpack_exp171()")
    with np.load(path) as d:
        arrays = {k: d[k].astype(np.float32) for k in ("input_to_E", "readout_projection", "artificial_to_E")}
    if arrays["input_to_E"].shape != (proto["n_input"], proto["n_e"]) or arrays["readout_projection"].shape != (
        proto["n_e"], proto["n_output"]) or arrays["artificial_to_E"].shape != (1, proto["n_e"]):
        raise ValueError("unexpected COBA + inhibition shapes")
    if not (arrays["artificial_to_E"] == 1).all():
        raise ValueError("COBA + inhibition: the artificial -> E weights should all be 1 uS")
    if teacher is None:
        teacher = load_network("ping", scratch)
    inhibition = ai.ArtificialInhibition(teacher, COBA_INH["teacher_cache"])
    digest = hashlib.sha256()
    for k in sorted(arrays):
        digest.update(np.ascontiguousarray(np.clip(arrays[k], 0, None)).tobytes())
    digest.update(json.dumps(dict(proto=proto, refractory_timing=COBA_INH["refractory_timing"],
                                  inhibition=inhibition.fingerprint()), sort_keys=True, default=str).encode())
    spec = dict(
        cell=COBA_INH["cell"],
        architecture="coba_inh",
        tau_gaba_ms=ai.TAU_GABA_MS,
        rate_ceiling_hz=25.0,
        refractory_timing=COBA_INH["refractory_timing"],
        source=f"exp171 25-Hz student ({path.name})",
        checkpoint_sha256=digest.hexdigest(),  # a fingerprint (see the docstring), not a file's SHA-256
        teacher=teacher.spec["cell"],
    )
    parameters = {
        "input_to_E.weight": torch.from_numpy(np.clip(arrays["input_to_E"], 0, None)),
        "readout_projection.weight": torch.from_numpy(np.clip(arrays["readout_projection"], 0, None)),
        "artificial_to_E.weight": torch.from_numpy(arrays["artificial_to_E"]),
    }
    bundle = author_network(proto, spec, "plasticity_rules_coba_inh")
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    checkpoint = write_checkpoint(bundle, parameters, scratch / "coba_inh_trained.pth")
    return TrainedNetwork(name="coba_inh", spec=spec, proto=proto, parameters=parameters, bundle=bundle,
                          checkpoint=checkpoint, pops=populations("coba_inh"), inhibition=inhibition)


def load_network(name, scratch, teacher=None):
    """Load, check and author one network; writes its checkpoint to ``scratch``.

    coba_inh: see load_coba_inh (``teacher``: the trained PING network, if already loaded)."""
    if name == "coba_inh":
        return load_coba_inh(scratch, teacher)
    conf, diagnostic, spec, weights = load_cell(CELLS[name])
    proto = protocol(conf, diagnostic)
    names = list(MAPPING) if spec["architecture"] == "ping" else list(MAPPING)[:2]
    parameters = {n: weights[MAPPING[n]].clone() for n in names}
    silent = ("W_ee.1", "W_ii.1") + (
        () if spec["architecture"] == "ping" else ("W_ei.1", "W_ie.1")
    )
    if any(weights[k].count_nonzero() for k in silent):
        raise ValueError(f"Unexpected nonzero recurrence: {name}")
    bundle = author_network(proto, spec, f"plasticity_rules_{name}")
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    checkpoint = write_checkpoint(bundle, parameters, scratch / f"{name}_trained.pth")
    return TrainedNetwork(
        name=name,
        spec=spec,
        proto=proto,
        parameters=parameters,
        bundle=bundle,
        checkpoint=checkpoint,
        pops=populations(spec["architecture"]),
    )


# ---------------------------------------------------------------------------
# MNIST, streams and inputs
# ---------------------------------------------------------------------------


MNIST_LOCAL = FOLDER / "data" / "5_rule_comparison" / "mnist" / "mnist_test.npz"


def load_mnist():
    """Official MNIST test set: pixels [10000, 784] in [0, 1], labels [10000].

    The local copy (data_io.save_mnist_cache: the uint8 test set) if it exists, else snnlab's loader (which downloads
    to /tmp/mnist). Both give uint8 / 255 in float32, so the pixels are bit-identical (15 Dec 2026: the local copy
    first, so a cluster node without internet needs no download)."""
    if MNIST_LOCAL.exists():
        with np.load(MNIST_LOCAL) as d:
            pixels = d["pixels"].astype(np.float32) / 255.0
            labels = d["labels"].astype(np.int64)
        if pixels.shape == (10000, 784) and labels.shape == (10000,):
            return np.ascontiguousarray(pixels), labels
    _, pixels, _, labels = sim.load_dataset(
        "mnist", split=True, evaluation_only=True, evaluation_split="test"
    )
    return np.ascontiguousarray(pixels, dtype=np.float32), np.asarray(labels)


def test_sample_indices(*, total_images=10000, samples=1000, seed=ACCURACY_SAMPLE_SEED):
    """The manuscript's ordered official-test subset (exp173); smaller sizes nest."""
    if type(samples) is not int or not 1 <= samples <= total_images:
        raise ValueError("Invalid test subset size")
    return np.random.RandomState(seed).choice(total_images, samples, replace=False)


def stream_pool(total_images, seed=STREAM_SEED):
    """Official-test indices outside the 1,000-image accuracy subset, seeded order."""
    held_out = test_sample_indices(total_images=total_images, samples=1000)
    pool = np.setdiff1d(np.arange(total_images), held_out)
    return np.random.default_rng(seed).permutation(pool)


def one_digit_stream(digit, labels, presentations=50, *, same_image=True):
    """One digit for the whole stream (exp006/exp007).

    same_image=True: the first pool image of the digit in every window (exp007's
    stream, so its frozen runs line up). False: a different image of the same
    digit in every window.
    """
    pool = stream_pool(len(labels))
    images = [int(i) for i in pool if labels[i] == digit]
    chosen = [images[0]] * presentations if same_image else images[:presentations]
    return [dict(image=i, label=int(labels[i])) for i in chosen]


def balanced_stream(labels, per_class=5, *, order_seed=STREAM_SEED + 10):
    """``per_class`` different images of every digit, in a seeded random order."""
    pool = stream_pool(len(labels))
    chosen = []
    for digit in range(10):
        chosen += [int(i) for i in pool if labels[i] == digit][:per_class]
    order = np.random.default_rng(order_seed).permutation(len(chosen))
    return [dict(image=chosen[k], label=int(labels[chosen[k]])) for k in order]


def encode(pixels, image, proto, index, seed=ENCODER_SEED):
    """One presentation's Poisson drive; seeded per index, identical across conditions."""
    generator = torch.Generator().manual_seed(seed + index)
    return sim.encode_images_poisson(
        torch.from_numpy(pixels[image : image + 1]),
        proto["steps"],
        proto["dt_ms"],
        proto["input_rate_hz"],
        generator=generator,
    )


def pixel_rates(pixels, images, proto):
    """Mean presynaptic rate (Hz) of every input over a list of images."""
    return proto["input_rate_hz"] * pixels[np.asarray(images)].mean(axis=0)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

CALCIUM_SET = "cortical_slices"  # Graupner & Brunel SI Table S2 (Sjöström et al. 2001)
RULE_SETTINGS = dict(
    k_stdp=10.0,  # STDP 10x faster than the papers: c_p, c_d x10, sigma x sqrt(10)
    k_scaling=100.0,  # scaling 100x faster: tau/100, beta x100, gamma x10^4
    c_d=0.003,  # van Rossum's depression per pair (before compression)
    sigma=0.015,  # van Rossum's noise (before compression)
    tau_ms=20.0,  # STDP window, both rules
    vr_pairing="restricted",  # van Rossum's nearest-spike pairing (his paper)
    gutig_pairing="all_to_all",  # Gütig's paper
    gutig_alpha=1.05,  # Gütig's paper; mu is then chosen to put the fixed point at w*
    existing_only=True,  # zero weights stay zero; see notebook 3.1
    vr_w_max_factor=4.0,  # van Rossum has no upper bound: w_max = 4 x largest weight
    apply_at=1e-4,
)

# Each rule as its paper defines it; homeostasis is varied on van Rossum's rule only
# (Gütig's and Graupner-Brunel's papers have none). Calcium uses the paper's
# cortical-slices fit (SI Table S2) and the paper's synaptic strength per synapse
# (common/calcium_rule.py). It has no fixed point that can be placed at w*, no
# noise and no speed matching, so it is reported apart ("separate").
#
# Two conditions test where the forgetting comes from (added after sections 1-2):
#   additive_network  van Rossum's rule without its weight dependence: depression
#                     c_p per pair instead of c_d w, so no fixed point pulls the
#                     weights to w*; only network homeostasis (goal: the trained
#                     network's own mean E rate) keeps the activity in place.
#   vr_paper_speed    van Rossum at the paper's speed (k_stdp = k_scaling = 1), to
#                     separate the rule from the 10x speed-up.
# A "settings" entry overrides RULE_SETTINGS for that condition only.
CONDITIONS = {
    "frozen": dict(rule=None, label="frozen"),
    "vr": dict(rule="vanrossum", noise=True, label="van Rossum"),
    "vr_cell": dict(
        rule="vanrossum",
        noise=True,
        homeostasis="cell",
        label="van Rossum + cell homeostasis",
    ),
    "vr_network": dict(
        rule="vanrossum",
        noise=True,
        homeostasis="network",
        label="van Rossum + network homeostasis",
    ),
    "additive_network": dict(
        rule="additive",
        noise=True,
        homeostasis="network",
        label="additive STDP + network homeostasis",
    ),
    "vr_no_noise": dict(rule="vanrossum", noise=False, label="van Rossum, no noise"),
    "vr_paper_speed": dict(
        rule="vanrossum",
        noise=True,
        settings=dict(k_stdp=1.0, k_scaling=1.0),
        label="van Rossum, paper speed",
    ),
    "gutig": dict(rule="gutig", label="Gütig"),
    "calcium": dict(
        rule="calcium", separate=True, label="calcium (Graupner-Brunel, cortical fit)"
    ),
}


def rule_parameters(w_in, rates_hz, settings=None):
    """Rule parameters of one network, set from its trained X -> E weights.

    w* (the uncorrelated fixed point of both STDP rules) is the rate-weighted mean
    of the existing synapses: if every synapse that sees input relaxed to w*, each
    cell would keep its mean drive. Van Rossum: c_p = c_d w*. Gütig: the paper's
    alpha, and mu chosen so that 1/(1 + alpha^(1/mu)) = w*/w_max; lambda makes the
    change per pair at w* equal van Rossum's. See notebook 3.1 for the argument.
    """
    s = dict(RULE_SETTINGS, **(settings or {}))
    w = np.asarray(w_in, dtype=np.float64)
    present = w > 0
    weight = present * np.asarray(rates_hz, dtype=np.float64)[:, None]
    w_star = float((w * weight).sum() / weight.sum())
    w_max = float(w.max())
    c_d = s["c_d"] * s["k_stdp"]
    w_hat = w_star / w_max
    alpha = s["gutig_alpha"]
    if not (0 < w_hat < 0.5 and alpha > 1):
        raise ValueError("Gütig's fixed point needs w*/w_max < 0.5 and alpha > 1")
    # Fixed point 1/(1 + alpha^(1/mu)) = w_hat  ->  mu = ln(alpha) / ln((1 - w_hat)/w_hat)
    mu = math.log(alpha) / math.log((1 - w_hat) / w_hat)
    a_minus = c_d * w_star / w_hat**mu  # depression per pair at w* equals van Rossum's
    k = s["k_scaling"]
    return dict(
        settings=s,
        w_star_us=w_star,
        w_max_trained_us=w_max,
        mean_all_us=float(w.mean()),
        mean_existing_us=float(w[present].mean()),
        zero_fraction=float(1 - present.mean()),
        vanrossum=dict(
            c_p_us=c_d * w_star,
            c_d=c_d,
            sigma=s["sigma"] * math.sqrt(s["k_stdp"]),
            tau_ms=s["tau_ms"],
            w_max_us=s["vr_w_max_factor"] * w_max,
            pairing=s["vr_pairing"],
        ),
        gutig=dict(
            mu=mu,
            alpha=alpha,
            lam=a_minus / (alpha * w_max),
            tau_ms=s["tau_ms"],
            w_max_us=w_max,
            w_hat_star=w_hat,
            pairing=s["gutig_pairing"],
        ),
        calcium=dict(
            set=CALCIUM_SET,
            params=dict(ref.GB_TABLE_S2[CALCIUM_SET]),
            rho0=1 - ref.GB_TABLE_S2[CALCIUM_SET]["beta"],
            # the largest reachable weight is b / (1 + (b - 1) rho0) x the trained one
            w_max_us=1.01
            * calcium_rule.reachable_factor(ref.GB_TABLE_S2[CALCIUM_SET])
            * w_max,
        ),
        scaling=dict(
            tau_rate_ms=1e5 / k,
            beta=4e-5 * k,
            gamma=1e-7 * k**2,
            apply_at=s["apply_at"],
        ),
    )


def plasticity_request(condition, params, goals_hz=None, *, seed=0, dt_ms=0.1):
    """None for frozen; otherwise the rule on input_to_E.

    goals_hz: the frozen run's rate of every E cell (Hz), needed for homeostasis.
    Cell homeostasis holds each cell at its own frozen rate; network homeostasis
    holds the population mean at the frozen mean.
    """
    spec = CONDITIONS[condition]
    rule = spec["rule"]
    if rule is None:
        return None
    if rule == "calcium":
        ca = params["calcium"]
        return Plasticity(
            rules={
                PLASTIC: calcium_rule.rule(
                    ca["params"], dt_ms=dt_ms, w_max_us=ca["w_max_us"], rho0=ca["rho0"]
                )
            }
        )
    s = params["settings"]
    common = dict(existing_only=s["existing_only"], seed=seed)
    homeostasis = spec.get("homeostasis", "none")
    if homeostasis != "none":
        if goals_hz is None:
            raise ValueError("homeostasis needs the frozen run's rates")
        goals = np.asarray(goals_hz, dtype=float)
        common.update(params["scaling"], homeostasis=homeostasis)
        if homeostasis == "cell":
            common["goals_hz"] = goals.tolist()
        else:
            common["goal_hz"] = float(goals.mean())
    if rule == "vanrossum":
        p = params["vanrossum"]
        sigma = p["sigma"] if spec.get("noise") else 0.0
        made = nr.vanrossum(
            c_p_us=p["c_p_us"],
            c_d=p["c_d"],
            tau_ms=p["tau_ms"],
            w_max_us=p["w_max_us"],
            sigma=sigma,
            pairing=p["pairing"],
            **common,
        )
    elif rule == "additive":
        # van Rossum's potentiation c_p, and the same constant depression c_p: no
        # weight dependence, so no fixed point; pairing and noise as van Rossum
        p = params["vanrossum"]
        sigma = p["sigma"] if spec.get("noise") else 0.0
        made = nr.rule(
            a_plus_us=p["c_p_us"],
            a_minus_us=p["c_p_us"],
            mu_plus=0.0,
            mu_minus=0.0,
            tau_ms=p["tau_ms"],
            w_max_us=p["w_max_us"],
            sigma=sigma,
            pairing=p["pairing"],
            **common,
        )
    elif rule == "gutig":
        p = params["gutig"]
        made = nr.gutig(
            lam=p["lam"],
            alpha=p["alpha"],
            mu=p["mu"],
            tau_ms=p["tau_ms"],
            w_max_us=p["w_max_us"],
            pairing=p["pairing"],
            **common,
        )
    else:
        raise ValueError(f"Unknown rule {rule!r}")
    return Plasticity(rules={PLASTIC: made})


# ---------------------------------------------------------------------------
# Running a stream
# ---------------------------------------------------------------------------


def log_bins(w_min=1e-5, w_max=1.0, n=80):
    return np.logspace(np.log10(w_min), np.log10(w_max), n + 1)


HIST_EDGES = log_bins()


def weight_summary(current, initial, mask=None):
    """Statistics of the plastic matrix at one boundary.

    ``mask`` marks input rows of interest (e.g. the shown digit's pixels).
    Changes are relative to the trained mean of the existing synapses.
    """
    present0 = initial > 0
    scale = initial[present0].mean()
    change = current - initial
    out = dict(
        mean=float(current.mean()),
        mean_existing=float(current[present0].mean()),
        std_existing=float(current[present0].std()),
        max=float(current.max()),
        zero_fraction=float((current == 0).mean()),
        created=float(((current > 0) & ~present0).mean()),
        rel_abs_change=float(np.abs(change[present0]).mean() / scale),
        rel_net_change=float(change[present0].mean() / scale),
        correlation=float(np.corrcoef(current[present0], initial[present0])[0, 1]),
        histogram=np.histogram(current[current > 0], bins=HIST_EDGES)[0],
        afferent_sum=current.sum(axis=0),
    )
    if mask is not None:
        for group, rows in (("digit", mask), ("other", ~mask)):
            sub0, sub = initial[rows], current[rows]
            keep = sub0 > 0
            out[f"{group}_rel_net_change"] = (
                float((sub - sub0)[keep].mean() / scale) if keep.any() else np.nan
            )
    return out


def _settings_key(*parts):
    text = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def run_stream(
    net,
    plan,
    pixels,
    request,
    *,
    snapshots=(0, 10, 25, 50),
    mask=None,
    noise_seed=None,
    progress=10,
    label="",
    index_offset=0,
):
    """One continuous trajectory over ``plan`` (no state reset), as in exp007.

    index_offset: the stream position of plan[0] (COBA + inhibition only: which presentation's inhibition to use;
    the input spikes' offset is set by run_7_steady_state.continued). The inhibition starts from its prehistory at
    plan[0] (the network starts from rest there) and is carried on after that.

    Returns a dict of numpy arrays: E/I spike times and cells, per-cell E counts per
    presentation, readout scores, weight summaries after every presentation,
    full weight matrices at ``snapshots`` (presentation boundaries), the
    homeostasis sensor (if any), and timings.
    """
    proto = net.proto
    steps, total = proto["steps"], len(plan)
    performance = sim.Performance(**PERFORMANCE)
    pops = net.pops
    times = {p: [] for p in pops}
    cells = {p: [] for p in pops}
    per_cell = np.zeros((total, proto["n_e"]), dtype=np.int16)
    counts = {p: np.zeros(total, dtype=np.int64) for p in pops}
    scores = np.zeros((total, proto["n_output"]), dtype=np.float32)
    digests = []
    initial = net.w_in
    plastic = request is not None
    summaries = [weight_summary(initial, initial, mask)] if plastic else []
    kept = {0: initial.astype(np.float32)} if plastic else {}
    sensor = []
    if noise_seed is not None:
        nr.reset_noise(noise_seed)
    state = None
    wall = []
    t_start = time.perf_counter()
    for index, item in enumerate(plan):
        drive = encode(pixels, item["image"], proto, index)
        digests.append(hashlib.sha256(drive.numpy().tobytes()).hexdigest()[:16])
        bindings = [sim.DenseArrayBinding("drive", drive)]
        if net.inhibition is not None:
            bindings.append(net.inhibition.stream_binding(index + index_offset, fresh=index == 0))
        events = {p: [] for p in pops}

        def collect(block, events=events):
            if block.kind == "spike_events":
                events[block.signal.split(".")[0]].append(block.values.cpu().numpy())

        tick = time.perf_counter()
        result = sim.simulate(
            bundle=net.bundle,
            checkpoint=net.checkpoint,
            input_bindings=bindings,
            seed=SEED,
            device="cpu",
            performance=performance,
            plasticity=request,
            runtime_state=state,
            diagnostics=False,
            recording=sim.RecordingSpec(
                signals=tuple(
                    sim.SignalRecording(p + ".spikes", kind="spike_events")
                    for p in pops
                ),
                sink=collect,
                sink_id="plasticity-rules.stream/v1",
                block_steps=steps,
            ),
            retain_parameters=False,
            retain_final_state=False,
            retain_runtime_state=True,
        )
        wall.append(time.perf_counter() - tick)
        state = result.runtime_state
        base = index * steps
        if state.completed_steps != base + steps:
            raise RuntimeError("Continued trajectory lost its step count")
        for p in pops:
            step, cell = _presentation_spikes(events[p], base, steps)
            counts[p][index] = len(step)
            times[p].append((step * proto["dt_ms"]).astype(np.float32))
            cells[p].append(cell.astype(np.int16))
            if p == "E":
                per_cell[index] = np.bincount(cell, minlength=proto["n_e"])
        scores[index] = result.outputs["class_scores"].cpu().numpy().reshape(-1)
        if plastic:
            custom = state.custom_state
            current = (
                custom[f"plasticity/{PLASTIC}/weight"].detach().cpu().numpy()
            ).astype(np.float64)
            summaries.append(weight_summary(current, initial, mask))
            if index + 1 in snapshots:
                kept[index + 1] = current.astype(np.float32)
            key = f"plasticity/{PLASTIC}/trace/rate"
            if key in custom:
                sensor.append(custom[key].detach().cpu().numpy().ravel().copy())
        done = index + 1
        if done == 1 or done % progress == 0 or done == total:
            spent = time.perf_counter() - t_start
            rate = counts["E"][index] / proto["n_e"] / (proto["presentation_ms"] / 1000)
            print(
                f"  {label} {done}/{total}: E {rate:5.1f} Hz | {spent / 60:5.1f} min, "
                f"about {spent / done * (total - done) / 60:5.1f} min left",
                flush=True,
            )
    out = dict(
        steps_per_presentation=steps,
        presentation_ms=proto["presentation_ms"],
        images=np.array([item["image"] for item in plan]),
        labels=np.array([item["label"] for item in plan]),
        input_sha=np.array(digests),
        scores=scores,
        per_cell_E=per_cell,
        wall_s=np.array(wall),
        ms_per_step=1000 * float(np.sum(wall)) / (steps * total),
    )
    for p in pops:
        out[f"{p}_time_ms"] = np.concatenate(times[p])
        out[f"{p}_cell"] = np.concatenate(cells[p])
        out[f"{p}_counts"] = counts[p]
    if plastic:
        out.update(_pack_weights(summaries, kept, sensor))
    return out


def _presentation_spikes(blocks, base, steps):
    """Trajectory steps and cells of one presentation's spike_events blocks."""
    rows = np.concatenate(blocks) if blocks else np.empty((0, 3))
    step = np.asarray(rows[:, 0], dtype=np.int64)
    if len(step) and step.min() < base:
        step = step + base  # window-relative steps -> trajectory steps
    if len(step) and (step.min() < base or step.max() >= base + steps):
        raise RuntimeError("Spike steps fall outside their presentation")
    return step, rows[:, 2].astype(np.int64)


def _pack_weights(summaries, kept, sensor):
    out = {}
    for key in summaries[0]:
        values = [s[key] for s in summaries]
        out[f"w_{key}"] = np.stack(values) if np.ndim(values[0]) else np.array(values)
    out["snapshot_at"] = np.array(sorted(kept))
    for b in sorted(kept):
        out[f"w_snapshot_{b:03d}"] = kept[b]
    if sensor:
        out["sensor_hz"] = np.stack(sensor)
    return out


def cached(path, key, compute, *, rerun=False):
    """Load ``path`` if it holds the result for ``key``; otherwise compute and save it.

    ``compute()`` returns a dict of numpy arrays. Returns (result, loaded). The key
    is stored next to the file (``.json``); a changed setting changes the key, so
    an outdated file is never reused.
    """
    path = Path(path)
    meta = path.with_suffix(".json")
    fresh = path.exists() and meta.exists() and not rerun
    if fresh and json.loads(meta.read_text()).get("key") == key:
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}, True
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    # atomic (15 Dec 2026): parallel jobs on a cluster may write the same file; a reader never sees half of one
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **result)
    os.replace(tmp, path)
    tmp_meta = meta.with_name(f".{meta.name}.{os.getpid()}.tmp")
    tmp_meta.write_text(json.dumps(dict(key=key, saved=time.strftime("%Y-%m-%d %H:%M:%S"))))
    os.replace(tmp_meta, meta)
    return result, False


cached_stream = cached
settings_key = _settings_key


def stream_key(net, plan, condition, params, goals_hz, extra=None):
    """Identifies a result: network, stream, rule and settings."""
    return _settings_key(
        net.spec["cell"],
        net.spec["checkpoint_sha256"],
        [item["image"] for item in plan],
        condition,
        CONDITIONS[condition],
        params if CONDITIONS[condition]["rule"] else None,
        None if goals_hz is None else np.round(np.asarray(goals_hz), 6).tolist(),
        extra,
        "stream/v1",
    )


# ---------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------


def accuracy(net, w_in, images, labels, scratch, *, batch_size=64, tag="eval"):
    """Frozen evaluation on fixed test images (exp002's protocol): the predicted class of every image.

    See ``evaluate`` (this is its ``pred``).
    """
    return evaluate(net, w_in, images, labels, scratch, batch_size=batch_size, tag=tag)["pred"]


def evaluate(net, w_in, images, labels, scratch, *, batch_size=64, tag="eval"):
    """Frozen evaluation on fixed test images (exp002's protocol).

    The weights are ``w_in`` (X -> E) and the trained rest, written to a checkpoint and simulated
    with no plasticity request: nothing changes during the test. Every image starts from rest.
    The same Poisson spikes for every call (one generator seeded with ACCURACY_ENCODER_SEED),
    so any difference comes from the weights.

    Returns pred [N] (argmax of the class scores: the decision), scores [N, 10] (time mean of each
    readout unit's pre-reset voltage, exp022's mem-mean readout) and readout_counts [N, 10] (each
    readout unit's spikes over the presentation, for the classification confidence).
    """
    parameters = dict(net.parameters)
    parameters[KEY] = torch.from_numpy(np.ascontiguousarray(w_in, dtype=np.float32))
    path = write_checkpoint(
        net.bundle, parameters, Path(scratch) / f"{net.name}_{tag}_accuracy_weights.pth"
    )
    performance = sim.Performance(**PERFORMANCE)

    def drives():
        generator = torch.Generator().manual_seed(ACCURACY_ENCODER_SEED)
        for start in range(0, len(labels), batch_size):
            batch = images[start : start + batch_size]
            yield start, len(batch), sim.encode_images_poisson(
                torch.from_numpy(batch),
                net.proto["steps"],
                net.proto["dt_ms"],
                net.proto["input_rate_hz"],
                generator=generator,
            )

    teacher = None
    if net.inhibition is not None:  # COBA + inhibition: the PING teacher on the same test spikes (computed once)
        drives_key = dict(images_sha=hashlib.sha256(np.ascontiguousarray(images, np.float32).tobytes()).hexdigest()[:16],
                          n=len(labels), batch_size=batch_size, seed=ACCURACY_ENCODER_SEED, steps=net.proto["steps"])
        teacher = net.inhibition.test_teacher(images, json.dumps(drives_key, sort_keys=True),
                                              lambda: (d for _, _, d in drives()))
    predictions, all_scores, all_counts = [], [], []
    for start, size, drive in drives():
        chunks = [(0, size)] if teacher is None else [
            (c, min(c + COBA_INH_EVAL_BATCH, size)) for c in range(0, size, COBA_INH_EVAL_BATCH)]
        parts = []
        for c0, c1 in chunks:
            bindings = [sim.DenseArrayBinding("drive", drive[:, c0:c1].contiguous())]
            if teacher is not None:
                values = net.inhibition.test_values(teacher, range(start + c0, start + c1))
                bindings.append(sim.DenseArrayBinding("inhibition", values))
            with torch.inference_mode():
                res = sim.simulate(
                    bundle=net.bundle,
                    checkpoint=path,
                    input_bindings=bindings,
                    seed=SEED,
                    device="cpu",
                    performance=performance,
                    diagnostics=False,
                    retain_parameters=False,
                    retain_final_state=False,
                    retain_runtime_state=False,
                )
            parts.append((res.outputs["class_scores"].cpu().numpy().reshape(c1 - c0, -1),
                          res.outputs["readout_count"].cpu().numpy().reshape(c1 - c0, -1)))
        scores = np.concatenate([p[0] for p in parts])
        if scores.shape != (size, net.proto["n_output"]):
            raise ValueError("Invalid classification scores")
        counts = np.concatenate([p[1] for p in parts])
        if counts.shape != scores.shape or (counts < 0).any():
            raise ValueError("Invalid readout spike counts")
        predictions.append(scores.argmax(axis=1))
        all_scores.append(scores.astype(np.float32))
        all_counts.append(np.rint(counts).astype(np.int32))
    return dict(pred=np.concatenate(predictions), scores=np.concatenate(all_scores),
                readout_counts=np.concatenate(all_counts))


def confidence(scores, readout_counts, labels):
    """Per test image: the classification confidence measures (NaN where undefined).

    spike_share   readout spikes of the true class / all readout spikes (the robustness measure asked for)
    score_share   the true class's score / the sum of all scores (the scores decide; they are >= 0 here)
    score_margin  (true class's score - best other score) / true class's score (> 0: correct, < 0: wrong)
    """
    scores = np.asarray(scores, dtype=np.float64)
    counts = np.asarray(readout_counts, dtype=np.float64)
    labels = np.asarray(labels)
    rows = np.arange(len(labels))
    true_s, true_c = scores[rows, labels], counts[rows, labels]
    other = scores.copy()
    other[rows, labels] = -np.inf
    with np.errstate(divide="ignore", invalid="ignore"):
        spike_share = np.where(counts.sum(1) > 0, true_c / counts.sum(1), np.nan)
        score_share = np.where(scores.sum(1) > 0, true_s / scores.sum(1), np.nan)
        score_margin = np.where(true_s > 0, (true_s - other.max(1)) / true_s, np.nan)
    return dict(spike_share=spike_share, score_share=score_share, score_margin=score_margin)


def accuracy_points(
    net, result, points, images, labels, scratch, *, trained=None, tag="eval", full=False
):
    """Predictions on the test images after each evaluation point of a stream.

    Each point is tested with the weights frozen as they were at that boundary (the
    snapshot the plastic stream saved there; ``evaluate``): plasticity is off during the test.
    points: {name: presentation boundary}; the plastic result must hold a weight
    snapshot at every boundary (a missing one is an error, since 15 Dec 2026; before, the
    trained predictions were used silently). Boundary 0 and a frozen result (no snapshots
    at all) reuse ``trained``, the trained network's predictions (full=True: its
    ``evaluate`` dict).

    full=False: {name: pred}. full=True: also {name + "__scores": [N, 10],
    name + "__readout_counts": [N, 10]}.
    """
    out = {}
    plastic = any(k.startswith("w_snapshot_") for k in result)

    def put(name, res):
        if full:
            if not isinstance(res, dict):
                raise ValueError("full=True needs the trained evaluation as a dict (evaluate)")
            out[name] = res["pred"]
            out[name + "__scores"] = res["scores"]
            out[name + "__readout_counts"] = res["readout_counts"]
        else:
            out[name] = res["pred"] if isinstance(res, dict) else res

    for name, boundary in points.items():
        snapshot = f"w_snapshot_{int(boundary):03d}"
        if boundary == 0 and trained is not None:
            put(name, trained)  # the trained weights: no need to evaluate again
            continue
        if snapshot not in result:
            if plastic:
                raise ValueError(f"{tag}: no weight snapshot at presentation {boundary}")
            if trained is None:
                raise ValueError(f"no weights at {boundary} and no trained predictions")
            put(name, trained)
            continue
        put(name, evaluate(
            net, result[snapshot], images, labels, scratch, tag=f"{tag}_{boundary}"
        ))
    return out


def test_set(pixels, labels, samples):
    """The first ``samples`` images of the fixed official-test subset (exp002)."""
    ids = test_sample_indices(total_images=len(labels), samples=samples)
    return ids, pixels[ids], labels[ids]


# ---------------------------------------------------------------------------
# One experiment (notebooks 3.2 and 3.3, and run_parallel.py)
# ---------------------------------------------------------------------------

PRESETS = dict(
    full=dict(
        presentations=50,
        accuracy_images=500,
        accuracy_at={"5 s": 25, "10 s": 50},
        snapshots=(0, 10, 25, 50),
        block_presentations=5,
    ),
    smoke=dict(
        presentations=3,
        accuracy_images=64,
        accuracy_at={"end": 3},
        snapshots=(0, 3),
        block_presentations=1,
    ),
)
STREAMS = {"one_digit": "02_one_digit", "ten_digits": "03_ten_digits"}
NOISE_SEED = 1000  # the same noise stream for every van Rossum condition


@dataclass
class Experiment:
    """Everything a stream notebook needs; identical in every process."""

    stream: str
    preset: str
    settings: dict
    nets: dict
    pixels: np.ndarray
    labels: np.ndarray
    plan: list
    mask: np.ndarray | None
    params: dict
    out: Path
    test_ids: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    points: dict
    duration_s: float
    rates: np.ndarray | None = None  # every test image's pixel rates (rule_parameters)


def setup(
    stream,
    preset="full",
    networks=("ping", "coba"),
    *,
    digit=2,
    same_image=True,
    per_class=5,
    out=None,
):
    """Networks, stream, test images and rule parameters of one stream notebook.

    one_digit: one image of ``digit`` in every 200-ms window (exp007's stream), or
    different images of it (same_image=False); ten_digits: ``per_class`` images
    of every digit in a seeded order. Results go to data/3_trained_networks/<nb>/.
    """
    if stream not in STREAMS:
        raise ValueError(f"stream must be one of {list(STREAMS)}")
    settings = PRESETS[preset]
    out = Path(out) if out else FOLDER / "data" / "3_trained_networks" / STREAMS[stream]
    out.mkdir(parents=True, exist_ok=True)
    nets = {n: load_network(n, out / "scratch") for n in networks}
    pixels, labels = load_mnist()
    if stream == "one_digit":
        plan = one_digit_stream(
            digit, labels, settings["presentations"], same_image=same_image
        )
        mask = pixels[plan[0]["image"]] > 0.25  # the digit's own pixels (exp007)
    else:
        plan = balanced_stream(labels, per_class)[: settings["presentations"]]
        mask = None
    proto = nets[networks[0]].proto
    test_ids, test_x, test_y = test_set(pixels, labels, settings["accuracy_images"])
    if set(test_ids.tolist()) & {item["image"] for item in plan}:
        raise ValueError("stream images overlap the test images")
    rates_all = pixel_rates(pixels, np.arange(len(pixels)), proto)
    return Experiment(
        stream=stream,
        preset=preset,
        settings=settings,
        nets=nets,
        pixels=pixels,
        labels=labels,
        plan=plan,
        mask=mask,
        params={n: rule_parameters(nets[n].w_in, rates_all) for n in networks},
        out=out,
        test_ids=test_ids,
        test_x=test_x,
        test_y=test_y,
        points={"trained": 0, **settings["accuracy_at"]},
        duration_s=len(plan) * proto["presentation_ms"] / 1000,
        rates=rates_all,
    )


def condition_params(exp, network, condition):
    """The rule parameters one condition uses.

    The network's own (exp.params), unless the condition has a "settings" entry:
    then they are computed again with those settings (vr_paper_speed runs at the
    papers' speed). The network's parameters are left unchanged, so the saved
    results of the other conditions keep their keys.
    """
    extra = CONDITIONS[condition].get("settings")
    if not extra:
        return exp.params[network]
    return rule_parameters(exp.nets[network].w_in, exp.rates, settings=extra)


def run_condition(exp, network, condition, *, rerun=False):
    """Simulate (or load) one network under one condition. Returns (result, loaded, s).

    Homeostasis conditions take each cell's frozen rate as its goal, so they run
    the frozen condition first if it is not saved yet. Every plastic run must see
    the frozen run's input spikes (SHA-256 per window).
    """
    net = exp.nets[network]
    spec = CONDITIONS[condition]
    frozen = None
    if condition != "frozen":
        frozen, _, _ = run_condition(exp, network, "frozen")
    goals = None
    if spec.get("homeostasis"):
        goals = frozen["per_cell_E"].sum(axis=0) / exp.duration_s
    params = condition_params(exp, network, condition)
    request = plasticity_request(
        condition,
        params,
        goals,
        seed=NOISE_SEED,
        dt_ms=net.proto["dt_ms"],
    )
    key = stream_key(
        net,
        exp.plan,
        condition,
        params,
        goals,
        extra=dict(snapshots=exp.settings["snapshots"], mask=exp.mask is not None),
    )
    compute = partial(
        run_stream,
        net,
        exp.plan,
        exp.pixels,
        request,
        snapshots=exp.settings["snapshots"],
        mask=exp.mask,
        noise_seed=NOISE_SEED,
        label=f"{net.label} {condition}",
    )
    tick = time.perf_counter()
    result, loaded = cached(
        exp.out / network / f"{condition}.npz", key, compute, rerun=rerun
    )
    seconds = time.perf_counter() - tick
    if frozen is not None and not np.array_equal(
        result["input_sha"], frozen["input_sha"]
    ):
        raise ValueError(
            f"{network}/{condition}: input spikes differ from the frozen run"
        )
    return result, loaded, seconds


def trained_predictions(exp, network, *, rerun=False):
    """The trained network's predictions on the test images (computed once)."""
    net = exp.nets[network]
    key = settings_key("trained", net.spec["checkpoint_sha256"], exp.test_ids.tolist())

    def compute():
        pred = accuracy(
            net, net.w_in, exp.test_x, exp.test_y, exp.out / "scratch", tag="trained"
        )
        return {"pred": pred}

    result, _ = cached(
        exp.out / network / "accuracy_trained.npz", key, compute, rerun=rerun
    )
    return result["pred"]


def accuracy_for(exp, network, condition, result, *, rerun=False):
    """Predictions at every evaluation point of one condition (cached)."""
    net = exp.nets[network]
    trained = trained_predictions(exp, network)
    key = settings_key(
        condition,
        exp.test_ids.tolist(),
        exp.points,
        result["input_sha"].tolist(),
        float(result["w_mean"][-1]) if "w_mean" in result else 0.0,
    )
    compute = partial(
        accuracy_points,
        net,
        result,
        exp.points,
        exp.test_x,
        exp.test_y,
        exp.out / "scratch",
        trained=trained,
        tag=condition,
    )
    pred, _ = cached(
        exp.out / network / f"accuracy_{condition}.npz", key, compute, rerun=rerun
    )
    return pred


ai._ENCODE[0] = encode  # the encoder as defined here (run_7_steady_state.continued replaces trained_networks.encode)
