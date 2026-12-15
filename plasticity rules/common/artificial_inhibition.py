"""COBA + inhibition (exp171's 25-Hz student) in snnlab: the artificial, PING-calibrated Poisson inhibition.

The network (common/trained_networks.author_network, architecture "coba_inh"): X -> E <- U, E -> readout, where U is
one private input channel per E cell (``inhibition``, continuous), reaching E_j through a frozen one-to-one GABA
projection ``artificial_to_E`` of weight 1 uS (tau 6 ms, E_inh = -80 mV). No biological I cell exists and nothing
feeds back from E: the inhibition follows the stimulus, not the student's own activity.

Per image (exp171 ``poisson_moment_matched_v1``; 5_rule_comparison/networks.py has the same in NumPy):
    teacher   the trained, frozen PING network (exp022 ping__rt25hz__seed42) on the SAME input spikes, from rest;
              g_j(t) is the inhibitory conductance its I cells put on E cell j (I -> E one step late)
    fit       a = exp(-dt / tau_GABA); mu_j, v_j = mean, variance of g_j over the 200 ms
              q_j = (1 + a) v_j / mu_j  (uS per event),   lambda_j = mu_j^2 (1 - a) / (dt (1 + a) v_j)  (Hz)
              (the exact stationary moments of g[n] = a g[n-1] + q N[n-1], N ~ Poisson(lambda dt)); mu_j = 0: none
    events    N_j[n] ~ Poisson(lambda_j dt), independent per step and channel, drawn with a torch generator seeded
              per presentation (stream: STREAM_SEED + presentation; test: TEST_SEED + position in the test set), so
              every variant and every test of the same presentation sees the same events
    input     u[0] = the 60-ms prehistory filtered to the first step (sum_{n<600} a^(599-n) q N[n]) when the network
              starts from rest ("fresh": every test image, and the first presentation of every 50-s segment, as in
              exp171), else q N[599]; u[t] = q N[599 + t] for t >= 1. With the synapse g[t] = a g[t-1] + u[t] this is
              networks.simulate's prehistory and one-step delay exactly; the neurons start at rest.

In a continuous stream (run_stream) the conductance is carried from one presentation into the next and the events
switch to the next image's q and lambda at the boundary (PING's I cells also carry on across a boundary).

What is cached (data/5_rule_comparison/networks/coba_inh_teacher/): the teacher's (q, lambda, mu, var) for every
presentation of a stream and for the test images. The keys hold the teacher's checkpoint, the images, the encoder
seeds and the batch size of the test drive (it decides the test spikes).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import lfilter

PREHISTORY_STEPS = 600  # exp171: 60 ms of inhibition-only prehistory before stimulus onset
TAU_GABA_MS = 6.0
STREAM_SEED = 171_100  # + global presentation index
TEST_SEED = 171_200  # + position in the test set
METHOD = "poisson_moment_matched_v1 (exp171), snnlab port 15 Dec 2026"
TEACHER_BATCH = 32


def _key(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def fit(mu, var, *, dt_ms, tau_ms=TAU_GABA_MS):
    """q (uS per event) and lambda (Hz) from the teacher conductance's mean and variance (any shape)."""
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    a = math.exp(-dt_ms / tau_ms)
    active = (mu > 0) & (var > 0)
    q = np.zeros_like(mu)
    rate = np.zeros_like(mu)
    q[active] = (1 + a) * var[active] / mu[active]
    rate[active] = mu[active] ** 2 * (1 - a) / ((dt_ms / 1000) * (1 + a) * var[active])
    return q, rate


def teacher_moments(ping, drive):
    """The trained PING network on ``drive`` [steps, B, 784] (every image from rest, no plasticity).

    Returns dict(mu, var [B, n_E] in uS and uS^2: mean and variance over time of the I -> E conductance on each
    E cell; rate_E, rate_I [B] in Hz)."""
    from snnlab import sim

    import trained_networks as tn

    steps, batch = int(drive.shape[0]), int(drive.shape[1])
    n_e, n_i = ping.proto["n_e"], ping.proto["n_i"]
    rows = []

    def collect(block):
        if block.kind == "spike_events":
            rows.append(block.values.cpu().numpy())

    with torch.inference_mode():
        result = sim.simulate(
            bundle=ping.bundle, checkpoint=ping.checkpoint, input_bindings=[sim.DenseArrayBinding("drive", drive)],
            seed=tn.SEED, device="cpu", performance=sim.Performance(**tn.PERFORMANCE), diagnostics=False,
            recording=sim.RecordingSpec(signals=(sim.SignalRecording("I.spikes", kind="spike_events"),), sink=collect,
                                        sink_id="plasticity-rules.coba-inh-teacher/v1", block_steps=steps),
            retain_parameters=False, retain_final_state=False, retain_runtime_state=False)
    ev = np.concatenate(rows) if rows else np.empty((0, 3))
    step, b_of, cell = (ev[:, k].astype(np.int64) for k in range(3))
    if len(step) and (step.min() < 0 or step.max() >= steps or b_of.max() >= batch):
        raise RuntimeError("teacher spikes fall outside the presentation")
    w_ie = ping.parameters["I_to_E.weight"].numpy().astype(np.float64)  # [I, E]
    a = math.exp(-ping.proto["dt_ms"] / ping.spec["tau_gaba_ms"])
    mu = np.zeros((batch, n_e))
    var = np.zeros((batch, n_e))
    for b in range(batch):
        keep = b_of == b
        raster = np.zeros((steps, n_i))
        np.add.at(raster, (step[keep], cell[keep]), 1.0)
        kick = np.zeros((steps, n_e))
        kick[1:] = raster[:-1] @ w_ie  # I -> E one step late
        g = lfilter([1.0], [1.0, -a], kick, axis=0)  # g[t] = a g[t-1] + kick[t]
        mu[b], var[b] = g.mean(axis=0), g.var(axis=0)
    counts_e = result.outputs["E_count"].cpu().numpy().reshape(batch, -1)
    counts_i = result.outputs["I_count"].cpu().numpy().reshape(batch, -1)
    seconds = steps * ping.proto["dt_ms"] / 1000
    return dict(mu=mu, var=var, rate_E=counts_e.sum(1) / n_e / seconds, rate_I=counts_i.sum(1) / n_i / seconds)


def _moments_to_arrays(parts, dt_ms):
    mu = np.concatenate([p["mu"] for p in parts])
    var = np.concatenate([p["var"] for p in parts])
    q, rate = fit(mu, var, dt_ms=dt_ms)
    return dict(q_us=q.astype(np.float32), rate_hz=rate.astype(np.float32), mu_us=mu.astype(np.float32),
                var_us2=var.astype(np.float32), teacher_rate_E_hz=np.concatenate([p["rate_E"] for p in parts]),
                teacher_rate_I_hz=np.concatenate([p["rate_I"] for p in parts]))


def _load_or_make(path, key, make):
    path = Path(path)
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists() and json.loads(meta.read_text()).get("key") == key:
        with np.load(path) as d:
            return {k: d[k] for k in d.files}
    out = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{np.random.randint(1 << 30)}.tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(path)
    meta.write_text(json.dumps(dict(key=key, method=METHOD, saved=time.strftime("%Y-%m-%d %H:%M:%S"))))
    return out


class ArtificialInhibition:
    """The student's inhibition: its PING teacher, the fitted (q, lambda) of every presentation, and the input."""

    def __init__(self, teacher, cache_dir):
        self.teacher = teacher  # trained_networks.TrainedNetwork of the trained PING network
        self.cache_dir = Path(cache_dir)
        self.dt_ms = teacher.proto["dt_ms"]
        self.steps = teacher.proto["steps"]
        self.n_e = teacher.proto["n_e"]
        self.a = math.exp(-self.dt_ms / TAU_GABA_MS)
        self.stream = None  # dict of arrays [presentations, n_E] once attach_stream ran
        self._test = {}

    # --- what identifies it -------------------------------------------------------------------------------------
    def fingerprint(self):
        return dict(method=METHOD, teacher=self.teacher.spec["cell"], teacher_sha256=self.teacher.spec["checkpoint_sha256"],
                    prehistory_steps=PREHISTORY_STEPS, tau_gaba_ms=TAU_GABA_MS, stream_seed=STREAM_SEED,
                    test_seed=TEST_SEED)

    # --- the teacher on a stream -------------------------------------------------------------------------------
    def attach_stream(self, plan, pixels, presentations, *, tag, progress=True):
        """(q, lambda) of presentations 0 .. presentations-1 of ``plan`` (computed once, then loaded).

        Presentation k's input spikes are trained_networks.encode(pixels, image_k, proto, k), the stream's own."""
        import trained_networks as tn

        plan = list(plan)[:presentations]
        images = [int(item["image"]) for item in plan]
        key = _key("coba-inh-stream-teacher/v1", self.fingerprint(), images, tn.ENCODER_SEED, self.steps)
        proto = self.teacher.proto

        def make():
            parts, tick = [], time.perf_counter()
            for start in range(0, len(plan), TEACHER_BATCH):
                idx = range(start, min(start + TEACHER_BATCH, len(plan)))
                # the original encoder (run_7_steady_state.continued may have shifted trained_networks.encode)
                drive = torch.cat([_ENCODE[0](pixels, images[k], proto, k) for k in idx], dim=1)
                parts.append(teacher_moments(self.teacher, drive))
                if progress:
                    done = idx[-1] + 1
                    spent = time.perf_counter() - tick
                    print(f"  COBA + inhibition: PING teacher on the stream {done}/{len(plan)} "
                          f"({spent / 60:.1f} min, about {spent / done * (len(plan) - done) / 60:.1f} min left)", flush=True)
            out = _moments_to_arrays(parts, self.dt_ms)
            out["images"] = np.asarray(images)
            return out

        self.stream = _load_or_make(self.cache_dir / f"stream_{tag}.npz", key, make)
        if len(self.stream["q_us"]) < presentations:
            raise RuntimeError("the stream teacher holds fewer presentations than asked for")
        return self.stream

    # --- the input of one presentation -------------------------------------------------------------------------
    def events(self, rate_hz, seed):
        """Poisson counts [PREHISTORY_STEPS + steps, n] (float32), seeded."""
        gen = torch.Generator().manual_seed(int(seed))
        lam = torch.as_tensor(np.asarray(rate_hz, dtype=np.float64) * self.dt_ms / 1000, dtype=torch.float64)
        return torch.poisson(lam.expand(PREHISTORY_STEPS + self.steps, lam.numel()).contiguous(), generator=gen).float()

    def input_values(self, q_us, rate_hz, seed, *, fresh):
        """The ``inhibition`` input of one presentation, [steps, n_E] float32 (uS per step)."""
        n = self.events(rate_hz, seed)
        art = n * torch.as_tensor(np.asarray(q_us, dtype=np.float32))[None, :]
        u = art[PREHISTORY_STEPS - 1 : PREHISTORY_STEPS - 1 + self.steps].clone()
        if fresh:  # the prehistory, filtered to the first step: sum_{n < 600} a^(599 - n) art[n]
            powers = torch.as_tensor(self.a ** np.arange(PREHISTORY_STEPS - 1, -1, -1), dtype=torch.float64)
            u[0] = (powers[:, None] * art[:PREHISTORY_STEPS].double()).sum(0).float()
        return u

    def stream_binding(self, index, *, fresh):
        """Presentation ``index`` (of the attached stream) as an snnlab input binding [steps, 1, n_E]."""
        from snnlab import sim

        if self.stream is None or index >= len(self.stream["q_us"]):
            raise RuntimeError(f"no teacher for presentation {index}: attach_stream first")
        u = self.input_values(self.stream["q_us"][index], self.stream["rate_hz"][index], STREAM_SEED + index, fresh=fresh)
        return sim.DenseArrayBinding("inhibition", u[:, None, :].contiguous())

    # --- the test images ----------------------------------------------------------------------------------------
    def test_teacher(self, images, drives_key, drives):
        """(q, lambda) of every test image (the teacher on the test drives; computed once, then loaded).

        drives: a callable yielding the test drives [steps, B, 784] in order (the same ones evaluate makes)."""
        if drives_key in self._test:
            return self._test[drives_key]
        key = _key("coba-inh-test-teacher/v1", self.fingerprint(), drives_key)

        def make():
            parts = [teacher_moments(self.teacher, d) for d in drives()]
            return _moments_to_arrays(parts, self.dt_ms)

        out = _load_or_make(self.cache_dir / f"test_{key}.npz", key, make)
        if len(out["q_us"]) != len(images):
            raise RuntimeError("the test teacher does not match the test images")
        self._test[drives_key] = out
        return out

    def test_values(self, teacher, positions):
        """The ``inhibition`` input of test images at ``positions`` (fresh), [steps, len(positions), n_E]."""
        return torch.stack([self.input_values(teacher["q_us"][p], teacher["rate_hz"][p], TEST_SEED + int(p), fresh=True)
                            for p in positions], dim=1)


_ENCODE = [None]  # trained_networks.encode as defined (set by trained_networks on import)
