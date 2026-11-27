"""Small helpers for running plastic snnlab simulations in these notebooks.

Everything goes through snnlab's public API (``snnlab.lang``, ``snnlab.sim``,
``snnlab.plasticity``). The patterns follow experiments/exp001/compute.py:
checkpoints for chosen initial weights, chunked ``sim.simulate`` calls that carry
``runtime_state`` forward, and spike_events recordings.

Two facts about snnlab 0.34.0 that the notebooks rely on:
- Plastic weights live in ``runtime_state.custom_state["plasticity/<projection>/weight"]``
  with shape [n_pre, n_post]; learning traces are under ``.../trace/<key>``.
- ``sim.ReplaySpikes`` replaces a population's emitted spikes before the
  plasticity step runs, so the rule reads exactly the imposed postsynaptic train.

Figures: ``theme()`` also makes every figure saved under ``data/<section>/<notebook>/``
land, as a copy, in ``<section>/results/<notebook>/`` next to the notebooks. ``data/``
is scratch (ignored by Git, overwritten by reruns); ``results/`` keeps the figures
even if a notebook's outputs are lost.
"""

from __future__ import annotations

import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from snnlab import lang, sim

PERFORMANCE = dict(compile_mode=None, precision="highest", projection_mode="fast")
HERE = Path(__file__).resolve().parent  # plasticity rules/common
FOLDER = HERE.parent  # plasticity rules
REPO = FOLDER.parent  # the repository root (experiments/theme.py)


def theme_module():
    """The repository's plotting theme module (experiments/theme.py), not applied."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from experiments import theme as t

    return t


def theme():
    """The repository's plotting theme (experiments/theme.py), applied.

    Also mirrors saved figures into the results folders (``mirror_figures``).
    """
    t = theme_module()
    t.apply()
    mirror_figures()
    return t


def results_dir(notebook):
    """Kept figures of one notebook, e.g. "1_rule_checks/01_stdp_windows".

    The folder is ``plasticity rules/<section>/results/<notebook name>``: next to the
    notebooks, and not ignored by Git (unlike ``data/``).
    """
    parts = Path(notebook).parts
    path = FOLDER / parts[0] / "results" / Path(*parts[1:])
    path.mkdir(parents=True, exist_ok=True)
    return path


def mirror_figures():
    """Copy every figure saved under data/<section>/<notebook>/ to its results folder.

    Wraps matplotlib's ``Figure.savefig`` once per session (``plt.savefig`` goes
    through it too). Figures saved anywhere else are left alone.
    """
    from matplotlib.figure import Figure

    if getattr(Figure.savefig, "mirrors_results", False):
        return
    save = Figure.savefig
    data = (FOLDER / "data").resolve()

    def savefig(self, fname, *args, **kwargs):
        out = save(self, fname, *args, **kwargs)
        if isinstance(fname, (str, Path)):
            path = Path(fname).resolve()
            if path.is_file() and path.is_relative_to(data):
                rel = path.relative_to(data)  # <section>/<notebook>/<file>
                if len(rel.parts) >= 3:
                    target = results_dir(Path(*rel.parts[:2])) / Path(*rel.parts[2:])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
        return out

    savefig.mirrors_results = True
    Figure.savefig = savefig


def data_dir(notebook):
    """Generated data for one notebook, e.g. "1_rule_checks/01_stdp_windows".

    The folder is ``plasticity rules/data/<notebook>``; every run overwrites it
    (scratch rules), and Git ignores it.
    """
    path = FOLDER / "data" / notebook
    path.mkdir(parents=True, exist_ok=True)
    return path


def as_input(spikes, dtype=torch.float32):
    """Boolean [steps, cells] -> tensor [steps, batch=1, cells] in ``dtype``."""
    array = np.ascontiguousarray(spikes[:, None, :], dtype=np.float64)
    return torch.from_numpy(array).to(dtype)


def replay(population, spikes, *, start_step, dt_ms):
    """Impose a population's spikes for one chunk (boolean [steps, cells])."""
    tensor = as_input(spikes)
    return sim.ReplaySpikes(
        population,
        sim.DenseSpikeReplay.from_tensor(tensor, start_step=start_step, dt_ms=dt_ms),
    )


def write_checkpoint(bundle, weights, path, *, seed=0):
    """Save a state dict whose named weights are replaced by ``weights``.

    ``weights`` maps native parameter names ("<projection>.weight") to arrays in
    snnlab's runtime layout [n_source, n_target]. Other parameters keep their
    initializer values.
    """
    built = sim.build(
        bundle=bundle,
        device="cpu",
        seed=seed,
        performance=sim.Performance(**PERFORMANCE),
    )
    parameters = built.model.parameter_map()
    with torch.no_grad():
        for name, value in weights.items():
            tensor = torch.as_tensor(np.asarray(value), dtype=parameters[name].dtype)
            if tuple(parameters[name].shape) != tuple(tensor.shape):
                raise ValueError(
                    f"{name}: expected shape {tuple(parameters[name].shape)}, "
                    f"got {tuple(tensor.shape)}"
                )
            parameters[name].copy_(tensor)
    torch.save(built.model.state_dict(), path)
    return Path(path)


def initial_parameters(bundle, *, seed=0):
    """Initial parameter values of a bundle (numpy, runtime layout)."""
    built = sim.build(
        bundle=bundle,
        device="cpu",
        seed=seed,
        performance=sim.Performance(**PERFORMANCE),
    )
    return {
        k: v.detach().cpu().numpy().copy()
        for k, v in built.model.parameter_map().items()
    }


@dataclass
class Chunk:
    """What one ``advance`` call returns."""

    start_step: int
    steps: int
    weights: dict
    spikes: dict
    traces: dict
    wall_s: float


@dataclass
class Trajectory:
    """One continuous plastic trajectory, simulated in chunks.

    plastic: projection names whose weights (and traces) are read after each chunk.
    record:  populations whose spikes are returned as boolean [steps, cells] arrays.
    dtype:   dtype of the input tensors; it must equal the parameters' dtype
             (float32 unless the bundle was built under torch.set_default_dtype).
    """

    bundle: object
    dt_ms: float
    plasticity: object = None
    checkpoint: Path | None = None
    plastic: tuple = ()
    record: tuple = ()
    sizes: dict = field(default_factory=dict)
    seed: int = 0
    dtype: torch.dtype = torch.float32
    state: object = None
    wall_s: float = 0.0
    steps_done: int = 0

    def advance(self, inputs, replays=None):
        """Simulate one chunk.

        inputs:  {input name: boolean [steps, cells]} for every graph input.
        replays: {population: boolean [steps, cells]} imposed spikes, or None.
        """
        steps = {a.shape[0] for a in inputs.values()}
        if len(steps) != 1:
            raise ValueError("all inputs of a chunk need the same number of steps")
        steps = steps.pop()
        start = self.steps_done
        events = {p: [] for p in self.record}

        def sink(block):
            if block.kind == "spike_events":
                events[block.signal.split(".")[0]].append(block.values.cpu().numpy())

        recording = (
            sim.RecordingSpec(
                signals=tuple(
                    sim.SignalRecording(p + ".spikes", kind="spike_events")
                    for p in self.record
                ),
                sink=sink,
                sink_id="plasticity-rules.chunk/v1",
                block_steps=steps,
            )
            if self.record
            else None
        )
        interventions = [
            replay(pop, spikes, start_step=start, dt_ms=self.dt_ms)
            for pop, spikes in (replays or {}).items()
        ]
        t0 = time.perf_counter()
        result = sim.simulate(
            bundle=self.bundle,
            checkpoint=self.checkpoint,
            input_bindings=[
                sim.DenseArrayBinding(k, as_input(v, self.dtype))
                for k, v in inputs.items()
            ],
            seed=self.seed,
            device="cpu",
            performance=sim.Performance(**PERFORMANCE),
            plasticity=self.plasticity,
            runtime_state=self.state,
            interventions=interventions,
            recording=recording,
            diagnostics=False,
            retain_parameters=True,
            retain_final_state=False,
            retain_runtime_state=True,
        )
        wall = time.perf_counter() - t0
        self.wall_s += wall
        self.state = result.runtime_state
        if self.state.completed_steps != start + steps:
            raise RuntimeError("the continued trajectory lost its step count")
        self.steps_done = start + steps
        custom = self.state.custom_state
        weights, traces = {}, {}
        for name in self.plastic:
            weights[name] = (
                custom[f"plasticity/{name}/weight"]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            prefix = f"plasticity/{name}/trace/"
            traces[name] = {
                key[len(prefix) :]: value.detach().cpu().numpy().astype(np.float64)
                for key, value in custom.items()
                if key.startswith(prefix)
            }
        spikes = {}
        for pop in self.record:
            rows = (
                np.concatenate(events[pop])
                if events[pop]
                else np.empty((0, 3), np.int64)
            )
            dense = np.zeros((steps, self.sizes[pop]), dtype=bool)
            if rows.size:
                local = rows[:, 0] - start
                if local.min() < 0 or local.max() >= steps:
                    raise RuntimeError("recorded spike outside its chunk")
                dense[local, rows[:, 2]] = True
            spikes[pop] = dense
        return Chunk(start, steps, weights, spikes, traces, wall)

    def per_step_ms(self):
        return 1000.0 * self.wall_s / max(self.steps_done, 1)


def coba_lif(**values):
    """A conductance LIF with free resting, reset and reversal potentials.

    snnlab's COBA_LIF kernel hard-codes E_L = -65, E_exc = 0, E_inh = -80 and
    V_reset = -65 mV (sim/graph/dynamics.py) and ignores resting_mv / reset_mv.
    COBA_ALIF with adaptation_increment_mv = 0 is the same exponential-Euler COBA
    LIF with every potential configurable, so it can build the papers' neurons.

    Required: tau_mem_ms, capacitance_nf, resting_mv, threshold_mv, reset_mv,
    exc_reversal_mv, inh_reversal_mv, refractory_ms.
    """
    return lang.COBA_ALIF(
        tau_mem=values["tau_mem_ms"] * lang.ms,
        capacitance_nf=values["capacitance_nf"],
        resting_mv=values["resting_mv"],
        threshold_mv=values["threshold_mv"],
        reset_mv=values["reset_mv"],
        refractory=values["refractory_ms"] * lang.ms,
        initial_voltage_mv=values.get("initial_voltage_mv", values["resting_mv"]),
        voltage_grad_dampen=1.0,
        excitatory_reversal_mv=values["exc_reversal_mv"],
        inhibitory_reversal_mv=values["inh_reversal_mv"],
        adaptation_increment_mv=0.0,
        initial_adaptation_mv=0.0,
        tau_adaptation=200.0 * lang.ms,
    )


def placeholder_neuron():
    """Neuron for populations whose spikes are imposed with ReplaySpikes."""
    return lang.COBA_LIF(tau_mem=20 * lang.ms, refractory=0 * lang.ms)


class Stopwatch:
    """Times a block and prints the result (AGENTS.md: report timings)."""

    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
        print(f"{self.label}: {self.seconds:.1f} s")
        return False
