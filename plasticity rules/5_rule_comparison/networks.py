"""The three networks the rules are tested on, in NumPy (no torch, no snnlab).

    PING      exp022 ``ping__rt25hz__seed42``: X -> E <-> I, E -> readout (25-Hz activity ceiling, seed 42)
    COBA      exp022 ``coba__rt25hz__seed42``: X -> E -> readout (its E-I weights are zero)
    COBA_INH  exp171 25-Hz student (run exp171-r048-compute, final epoch): the COBA network above fine-tuned
              for 10 epochs with *artificial* inhibition, X -> E <- U, E -> readout, where U is one private
              Poisson channel per E cell (frozen identity projection U -> E, weight 1 uS). Each channel's
              event amplitude q_j and rate lambda_j are fitted *per image* to the conductance that the frozen
              PING teacher (exp022 ``ping__rt25hz__seed42``) puts on E cell j for that image
              (exp171 ``poisson_moment_matched_v1``):
                  a = exp(-dt / tau_GABA),  mu_j, v_j = mean, variance over time of g_ping_j(t)
                  q_j = (1 + a) v_j / mu_j,  lambda_j = mu_j^2 (1 - a) / (dt (1 + a) v_j)
              g_j[n] = a g_j[n-1] + q_j N_j[n-1],  N_j[n] ~ Poisson(lambda_j dt); 60-ms inhibition-only
              prehistory; neurons start fresh at stimulus onset. No biological I cell fires.

The update equations are snnlab 0.34.0's, copied (common/trained_networks.py and exp171/recipe.py author the
same networks in snnlab):
  * COBA LIF, exponential Euler with g held over the step (snnlab.sim.graph.dynamics.lif_step_expeuler):
        g_tot = g_L + g_e + g_i,  v_inf = (g_L E_L + g_e E_e + g_i E_i) / g_tot,
        v <- v_inf + (v - v_inf) exp(-dt g_tot / C);  spike if v >= -50 mV and not refractory; then -65 mV.
        E: C = 1 nF, g_L = 0.05 uS (tau 20 ms); I: C = 0.5 nF, g_L = 0.1 uS (tau 5 ms);
        E_L = -65, E_e = 0, E_i = -80 mV; refractory 1.2 ms (E), 0.6 ms (I) = 12 / 6 steps.
  * refractory timing: exp022's networks as the rest of this folder runs them (snnlab's default,
    "following_steps": 12 / 6 silent steps); exp171 as it was trained ("legacy_coba": 11 / 5 silent steps).
  * synapses: g <- exp(-dt/tau) g + (spikes @ W), weights in uS (a spike adds w to g).
    AMPA tau 2 ms, GABA tau 6 ms. X -> E acts in the same step; E -> I, I -> E and U -> E one step later.
  * readout: leaky integrator, tau 2 ms, soft reset at 1; the class score is the time mean of the pre-reset
    voltage (exp022/exp171's decision rule).
  * input: Bernoulli spikes per 0.1-ms step with p = pixel * 25 Hz * dt (snnlab.sim.encode_images_poisson).
    NumPy's generator is used here, so the spike trains are not snnlab's (same statistics, other draws).

Usage (from a notebook in 5_rule_comparison):
    import networks as nw
    nets = nw.load_all()                                    # {"ping", "coba", "coba_inh"}
    pixels, labels = nw.load_mnist()
    x = nw.encode(pixels[i], np.random.default_rng(0))      # bool [2000, 784]
    teacher = nw.simulate(nets["ping"], x)                  # PING run, also its g_inh on E
    inh = nw.fit_inhibition(teacher["g_inh_E"])             # q_j, lambda_j for this image
    run = nw.simulate(nets["coba_inh"], x, inhibition=inh, rng=np.random.default_rng(1))
"""

from __future__ import annotations

import collections
import hashlib
import io
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent  # plasticity rules/5_rule_comparison
FOLDER = HERE.parent  # plasticity rules
DATA = FOLDER / "data"
EXP022 = DATA / "exp022-rate_penalty_training" / "weights"
EXP171_RAW = DATA / "tensors.npz"  # as downloaded from the exp171 page (25-Hz ceiling)
NETWORK_DIR = DATA / "5_rule_comparison" / "networks"
EXP171_NPZ = NETWORK_DIR / "coba_inh__rt25hz__seed42.npz"
MNIST = DATA / "5_rule_comparison" / "mnist" / "mnist_test.npz"

NAMES = ("ping", "coba", "coba_inh")
LABELS = {"ping": "PING", "coba": "COBA", "coba_inh": "COBA + inhibition"}
CELLS = {"ping": "ping__rt25hz__seed42", "coba": "coba__rt25hz__seed42"}
EXP171_URL = ("https://assets.eoinmurray.info/pingstore-v2/runs/exp171-r061-compute/export/"
              "exp171-r048-compute--final.checkpoint/tensors.npz")

# --- shared settings (exp022 recipe; exp171 recipe.configuration) -------------------------------------------
DT_MS = 0.1
STEPS = 2000  # 200 ms
PREHISTORY_STEPS = 600  # exp171: 60 ms of artificial inhibition before stimulus onset
N_IN, N_E, N_I, N_OUT = 784, 1024, 256, 10
INPUT_RATE_HZ = 25.0
TAU_AMPA_MS, TAU_GABA_MS, TAU_READOUT_MS = 2.0, 6.0, 2.0
E_L, E_EXC, E_INH = -65.0, 0.0, -80.0
V_TH, V_RESET, V_FLOOR = -50.0, -65.0, -200.0
NEURON = {"E": dict(c_nf=1.0, g_l_us=0.05, refractory_ms=1.2), "I": dict(c_nf=0.5, g_l_us=0.1, refractory_ms=0.6)}
REFRACTORY_TIMING = {"ping": "following_steps", "coba": "following_steps", "coba_inh": "legacy_coba"}

# --- exp171's export: tensor_0000 ... tensor_0012 are the student's state dict, then AdamW's state ----------
# Identified by shape, value and by the recipe (TRAINABLE = input_to_E, readout_projection; frozen E_to_I,
# I_to_E, artificial_to_E); checked by ``unpack_exp171``.
EXP171_TENSORS = {
    "tensor_0000": ("E_to_I", "weight [E 1024, I 256], uS; all zero (I silent in the student)"),
    "tensor_0001": ("I_to_E", "weight [I 256, E 1024], uS; all zero"),
    "tensor_0002": ("artificial_to_E", "one-to-one weight U_j -> E_j [1, 1024], uS; all 1 (frozen)"),
    "tensor_0003": ("input_to_E", "weight [X 784, E 1024], uS; trained"),
    "tensor_0004": ("readout_projection", "weight [E 1024, readout 10]; trained"),
    "tensor_0005": ("adam_exp_avg/input_to_E", "AdamW first moment of input_to_E"),
    "tensor_0006": ("adam_exp_avg_sq/input_to_E", "AdamW second moment of input_to_E"),
    "tensor_0007": ("adam_step/input_to_E", "AdamW step count (250 = 10 epochs x 25 batches)"),
    "tensor_0008": ("adam_exp_avg/readout_projection", "AdamW first moment of the readout"),
    "tensor_0009": ("adam_exp_avg_sq/readout_projection", "AdamW second moment of the readout"),
    "tensor_0010": ("adam_step/readout_projection", "AdamW step count"),
    "tensor_0011": ("rng_state/torch_cpu", "torch generator state (5056 bytes; seeded 171003, exp171's shuffle seed)"),
    "tensor_0012": ("rng_state/aux", "16-byte generator state, seed 171003"),
}


# ----------------------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------------------


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_pth(path):
    """A ``torch.save``d state dict as NumPy arrays, without torch (only tensors and dicts are unpickled)."""
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split("/")[0]
    dtypes = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64,
              "IntStorage": np.int32, "HalfStorage": np.float16, "BoolStorage": np.bool_, "ByteStorage": np.uint8}

    def rebuild(storage, offset, size, stride, *_):
        if not len(size):
            return np.array(storage[offset])
        view = np.lib.stride_tricks.as_strided(storage[offset:], shape=size,
                                               strides=[s * storage.itemsize for s in stride])
        return np.array(view)

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            if name == "_rebuild_tensor_v2":
                return rebuild
            if name == "_rebuild_parameter":
                return lambda data, *_: data
            if name in dtypes:
                return dtypes[name]
            if (module, name) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            raise pickle.UnpicklingError(f"refused {module}.{name}")

        def persistent_load(self, pid):
            _, dtype, key, _, numel = pid
            return np.frombuffer(z.read(f"{root}/data/{key}"), dtype=dtype)[:numel]

    return dict(Reader(io.BytesIO(z.read(f"{root}/data.pkl"))).load())


def unpack_exp171(src=EXP171_RAW, dst=EXP171_NPZ, *, check_against=None):
    """exp171's anonymous ``tensors.npz`` -> a named npz + json next to it. Returns the named arrays.

    ``check_against``: the exp022 COBA state dict, to report how far fine-tuning moved the weights.
    """
    raw = np.load(src)
    if sorted(raw.files) != sorted(EXP171_TENSORS):
        raise ValueError(f"unexpected tensors: {raw.files}")
    named = {EXP171_TENSORS[k][0]: raw[k] for k in raw.files}
    shapes = {"E_to_I": (N_E, N_I), "I_to_E": (N_I, N_E), "artificial_to_E": (1, N_E),
              "input_to_E": (N_IN, N_E), "readout_projection": (N_E, N_OUT)}
    for k, shape in shapes.items():
        if named[k].shape != shape or not np.isfinite(named[k]).all() or (named[k] < 0).any():
            raise ValueError(f"{k}: unexpected shape or values")
    if named["E_to_I"].any() or named["I_to_E"].any() or not (named["artificial_to_E"] == 1).all():
        raise ValueError("the student's E-I weights should be 0 and its U -> E weights 1")
    if int(named["adam_step/input_to_E"]) != 250:
        raise ValueError("not a final (10-epoch) checkpoint")
    meta = dict(
        network="coba_inh",
        description="COBA with artificial (PING-calibrated, per image) Poisson inhibition; exp171 25-Hz student",
        source_url=EXP171_URL, source_file=str(Path(src).name), source_sha256=sha256(src),
        run="exp171-r048-compute (final epoch), exported by exp171-r061-compute",
        fine_tuned_from="exp022 coba__rt25hz__seed42 (exp171 recipe: source_run exp022-r015-compute)",
        teacher="exp022 ping__rt25hz__seed42 (frozen; supplies each image's inhibition moments)",
        rate_ceiling_hz=25.0, rate_penalty_strength=0.041, epochs=10, batch_size=256, lr=4e-4,
        trainable=["input_to_E", "readout_projection"],
        tensors={k: dict(name=v[0], meaning=v[1], shape=list(raw[k].shape)) for k, v in EXP171_TENSORS.items()},
        units="weights in uS (a spike adds w to the conductance); readout dimensionless",
        refractory_timing="legacy_coba", inhibition_prehistory_ms=60.0, tau_gaba_ms=TAU_GABA_MS,
        inhibition_method="poisson_moment_matched_v1",
    )
    if check_against is not None:
        w0 = check_against["W_ff.0"].astype(np.float64)
        w1 = named["input_to_E"].astype(np.float64)
        meta["change_from_exp022_coba"] = dict(
            mean_weight_before=float(w0.mean()), mean_weight_after=float(w1.mean()),
            nonzero_before=int((w0 > 0).sum()), nonzero_after=int((w1 > 0).sum()),
            correlation=float(np.corrcoef(w0.ravel(), w1.ravel())[0, 1]))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **{k.replace("/", "__"): v for k, v in named.items()})
    Path(dst).with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return named


def load_network(name):
    """One network as a dict: name, label, W_in [784, E], W_ei [E, I] or None, W_ie [I, E] or None,
    W_out [E, 10], refractory_timing, inhibition ("ping", "none" or "artificial"). Weights float32, >= 0."""
    if name in CELLS:
        sd = load_pth(EXP022 / CELLS[name] / "weights_final.pth")
        w = {k: np.clip(v.astype(np.float32), 0, None) for k, v in sd.items()}
        if w["W_ee.1"].any() or w["W_ii.1"].any():
            raise ValueError("unexpected E-E or I-I weights")
        ping = name == "ping"
        if not ping and (w["W_ei.1"].any() or w["W_ie.1"].any()):
            raise ValueError("COBA should have no E-I weights")
        return dict(name=name, label=LABELS[name], W_in=w["W_ff.0"], W_out=w["W_ff.1"],
                    W_ei=w["W_ei.1"] if ping else None, W_ie=w["W_ie.1"] if ping else None,
                    refractory_timing=REFRACTORY_TIMING[name], inhibition="ping" if ping else "none",
                    source=f"exp022 {CELLS[name]}/weights_final.pth")
    if name == "coba_inh":
        if not EXP171_NPZ.exists():
            unpack_exp171()
        d = np.load(EXP171_NPZ)
        return dict(name=name, label=LABELS[name], W_in=d["input_to_E"].astype(np.float32),
                    W_out=d["readout_projection"].astype(np.float32), W_ei=None, W_ie=None,
                    refractory_timing=REFRACTORY_TIMING[name], inhibition="artificial",
                    source=f"exp171 25-Hz student ({EXP171_NPZ.name})")
    raise KeyError(name)


def load_all():
    return {n: load_network(n) for n in NAMES}


def load_mnist(path=MNIST):
    """The local copy of the official MNIST test set: pixels float32 [10000, 784] in [0, 1], labels."""
    with np.load(path) as d:
        return d["pixels"].astype(np.float32) / 255.0, d["labels"].astype(np.int64)


def encode(pixels, rng, *, steps=STEPS, rate_hz=INPUT_RATE_HZ, dt_ms=DT_MS):
    """One image's input: bool [steps, 784], Bernoulli per step with p = pixel * rate * dt."""
    return rng.random((steps, pixels.size), dtype=np.float32) < pixels[None, :] * (rate_hz * dt_ms / 1000.0)


# ----------------------------------------------------------------------------------------------------------
# Artificial inhibition (exp171 poisson_moment_matched_v1)
# ----------------------------------------------------------------------------------------------------------


def fit_inhibition(g_teacher, *, dt_ms=DT_MS, tau_ms=TAU_GABA_MS):
    """Per E cell q_j (uS per event) and lambda_j (Hz) from one image's teacher conductance [steps, E].

    Exact stationary moments of the discrete filter g[n] = a g[n-1] + q N[n-1], N ~ Poisson(lambda dt):
    mean = lambda dt q / (1 - a), variance = lambda dt q^2 / (1 - a^2). Silent channels (mu = 0) get none.
    """
    g = np.asarray(g_teacher, dtype=np.float64)
    mu, var = g.mean(0), g.var(0)
    a = np.exp(-dt_ms / tau_ms)
    active = mu > 0
    if np.any(active & (var == 0)):
        raise ValueError("a constant positive conductance cannot be made by Poisson events")
    q = np.zeros_like(mu)
    rate = np.zeros_like(mu)
    q[active] = (1 + a) * var[active] / mu[active]
    rate[active] = mu[active] ** 2 * (1 - a) / ((dt_ms / 1000) * (1 + a) * var[active])
    return dict(q_us=q, rate_hz=rate, mu_us=mu, var_us2=var)


def expected_moments(rate_hz, q_us, *, dt_ms=DT_MS, tau_ms=TAU_GABA_MS):
    a = np.exp(-dt_ms / tau_ms)
    k = rate_hz * dt_ms / 1000
    return k * q_us / (1 - a), np.sqrt(k * q_us ** 2 / (1 - a ** 2))


def artificial_events(inhibition, rng, *, steps=STEPS, prehistory=PREHISTORY_STEPS, dt_ms=DT_MS):
    """Poisson event counts [prehistory + steps, E] (int), independent per step and channel."""
    lam = inhibition["rate_hz"] * dt_ms / 1000
    return rng.poisson(lam, size=(prehistory + steps, lam.size))


# ----------------------------------------------------------------------------------------------------------
# Simulation (one image, one trial)
# ----------------------------------------------------------------------------------------------------------


def _lif_step(v, ref, g_e, g_i, c_nf, g_l, ref_steps, timing):
    g_tot = g_l + g_e + g_i
    v_inf = (g_l * E_L + g_e * E_EXC + g_i * E_INH) / g_tot
    v = v + (v_inf - v) * (1.0 - np.exp(-DT_MS * g_tot / c_nf))
    np.maximum(v, V_FLOOR, out=v)
    active = ref == 0
    ref = np.maximum(ref - 1, 0)
    can = active if timing == "following_steps" else ref == 0
    s = (v >= V_TH) & can
    v = np.where(s | ~can, V_RESET, v)
    ref = np.where(s, ref_steps, ref)
    return v, ref, s


def simulate(net, x, *, inhibition=None, rng=None, record_g=True, record_v=False):
    """Run one presentation. x: bool [steps, 784] input spikes.

    net["inhibition"] == "artificial" needs ``inhibition`` (from ``fit_inhibition``) and ``rng`` (event draws).
    Returns spikes_E [steps, E] bool, spikes_I [steps, I] bool or None, rates (Hz), scores [10] (time mean of the
    readout's pre-reset voltage), prediction (argmax of scores), readout_counts [10] (readout spikes per class),
    and (record_g) g_exc_E, g_inh_E [steps, E] in uS (the inhibitory conductance on E: from I in PING,
    artificial in COBA_INH, zero in COBA); with an artificial run also the event counts (``events_U``).
    """
    steps = x.shape[0]
    ff32 = np.float32
    a_ampa, a_gaba = ff32(np.exp(-DT_MS / TAU_AMPA_MS)), ff32(np.exp(-DT_MS / TAU_GABA_MS))
    b_out = ff32(np.exp(-DT_MS / TAU_READOUT_MS))
    timing = net["refractory_timing"]
    pE, pI = NEURON["E"], NEURON["I"]
    refE, refI = round(pE["refractory_ms"] / DT_MS), round(pI["refractory_ms"] / DT_MS)
    has_i = net["inhibition"] == "ping"

    vE = np.full(N_E, V_RESET, ff32); rE = np.zeros(N_E, np.int32)
    geE = np.zeros(N_E, ff32); giE = np.zeros(N_E, ff32)
    sE_prev = np.zeros(N_E, bool)
    if has_i:
        vI = np.full(N_I, V_RESET, ff32); rI = np.zeros(N_I, np.int32)
        geI = np.zeros(N_I, ff32); sI_prev = np.zeros(N_I, bool)
        S_I = np.zeros((steps, N_I), bool)
    art = None
    if net["inhibition"] == "artificial":
        if inhibition is None or rng is None:
            raise ValueError("COBA + inhibition needs the fitted inhibition and a generator")
        counts = artificial_events(inhibition, rng, steps=steps)
        art = (counts * inhibition["q_us"][None, :]).astype(ff32)  # q N, uS
        for n in range(PREHISTORY_STEPS - 1):  # the prehistory: g[n] = a g[n-1] + qN[n-1]
            giE = a_gaba * giE + art[n]
        pending = art[PREHISTORY_STEPS - 1]
        art = art[PREHISTORY_STEPS:]
    vR = np.zeros(N_OUT, ff32); score_sum = np.zeros(N_OUT, np.float64); out_counts = np.zeros(N_OUT, np.int64)
    S_E = np.zeros((steps, N_E), bool)
    if record_g:
        G_exc = np.zeros((steps, N_E), ff32); G_inh = np.zeros((steps, N_E), ff32)
    if record_v:
        V_E = np.zeros((steps, N_E), ff32)
    W_in, W_out = net["W_in"], net["W_out"]
    for t in range(steps):
        # E: X -> E now, I -> E (or U -> E) one step late
        idx = np.flatnonzero(x[t])
        geE = a_ampa * geE + (W_in[idx].sum(0) if idx.size else 0)
        if has_i:
            j = np.flatnonzero(sI_prev)
            giE = a_gaba * giE + (net["W_ie"][j].sum(0) if j.size else 0)
        elif art is not None:
            giE = a_gaba * giE + (pending if t == 0 else art[t - 1])
        vE, rE, sE = _lif_step(vE, rE, geE, giE, ff32(pE["c_nf"]), ff32(pE["g_l_us"]), refE, timing)
        # I: E -> I one step late
        if has_i:
            k = np.flatnonzero(sE_prev)
            geI = a_ampa * geI + (net["W_ei"][k].sum(0) if k.size else 0)
            vI, rI, sI = _lif_step(vI, rI, geI, ff32(0), ff32(pI["c_nf"]), ff32(pI["g_l_us"]), refI, timing)
            S_I[t] = sI; sI_prev = sI
        # readout (leaky integrator, soft reset at 1), driven by this step's E spikes
        k = np.flatnonzero(sE)
        drive = W_out[k].sum(0) if k.size else 0
        pre = b_out * vR + (1 - b_out) / DT_MS * drive
        score_sum += pre
        fired = pre >= 1.0
        out_counts += fired
        vR = pre - fired
        S_E[t] = sE; sE_prev = sE
        if record_g:
            G_exc[t] = geE; G_inh[t] = giE
        if record_v:
            V_E[t] = vE
    dur_s = steps * DT_MS / 1000
    out = dict(network=net["name"], spikes_E=S_E, spikes_I=S_I if has_i else None,
               rate_E_hz=float(S_E.sum() / N_E / dur_s), rate_I_hz=float(S_I.sum() / N_I / dur_s) if has_i else 0.0,
               scores=score_sum / steps, prediction=int(np.argmax(score_sum)), readout_counts=out_counts)
    if record_g:
        out.update(g_exc_E=G_exc, g_inh_E=G_inh)
    if record_v:
        out["v_E"] = V_E
    if art is not None:
        out["events_U"] = counts[PREHISTORY_STEPS:].astype(np.int16)
    return out


def run_image(nets, pixels, *, seed, names=NAMES):
    """All three networks on one image, with the same input spikes; COBA_INH's inhibition fitted to
    this image's PING run (the teacher sees the same input draw). Returns {name: run}, plus "fit"."""
    rng = np.random.default_rng(seed)
    x = encode(pixels, rng)
    runs = {}
    need_teacher = "coba_inh" in names
    if "ping" in names or need_teacher:
        runs["ping"] = simulate(nets["ping"], x)
    if "coba" in names:
        runs["coba"] = simulate(nets["coba"], x)
    if need_teacher:
        fit = fit_inhibition(runs["ping"]["g_inh_E"])
        runs["coba_inh"] = simulate(nets["coba_inh"], x, inhibition=fit, rng=np.random.default_rng([seed, 171]))
        runs["fit"] = fit
    runs["input"] = x
    return runs
