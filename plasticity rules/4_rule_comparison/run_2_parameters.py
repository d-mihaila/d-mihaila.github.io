"""Part 2: what one or two parameters of each rule do, in a feed-forward network.

The "dummy" network is a feed-forward slice of PING without the rhythm:

    200 Poisson inputs (10 Hz) --plastic X->E--> 100 E cells <-- 50 Poisson inhibitory inputs (20 Hz)

- E cells: PING's E cell (snnlab COBA_LIF, tau 20 ms, AMPA 2 ms, GABA 6 ms), no recurrence.
- X->E weights: one random matrix for every condition, normal with the mean of
  PING's fixed point w* (the rate-weighted mean of its trained X->E weights) and
  the SD of PING's existing trained weights; negative draws are drawn again, so
  every synapse exists and starts in PING's range.
- Inhibition: fixed weights, scaled once (calibration, 2 s) so that the frozen
  network fires at --target-hz (default 18 Hz, PING's E rate on the MNIST streams).
- Rules: exactly the code and the parameters of the PING runs (part 3):
  common/network_rules.py and common/calcium_rule.py with PING's rule_parameters
  (STDP 10x and ADS 100x faster than the papers, calcium at its paper's speed).
  ADS (van Rossum's scaling) holds each cell at its own frozen rate.
- Every condition sees the same input spikes, so differences are the rule's.

One parameter is changed at a time, around PING's value:

    van Rossum   STDP window tau = 10, 20 (paper), 40 ms         [STDP and STDP + ADS]
                 noise sigma = 0, paper, 2 x paper                [STDP and STDP + ADS]
    Gütig        mu = 0.005, PING's (~0.027), 0.2, 1, with alpha set so that the
                 fixed point stays at w* (mu changes only how hard it pulls)
                 alpha = 1.02, 1.05 (paper), 1.10 at PING's mu (alpha moves w*)
    calcium      C_post x 0.6, 0.8, 1, 1.2 (dendritic location, the paper's Fig. 5)
                 C_pre x 0.5, 1, 1.5

From the repository root:

    caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_2_parameters.py"

About 15-30 min with the default 4 workers (each plastic step of snnlab costs a few
ms here). --seconds 20 runs longer; --smoke checks the pipeline in about a minute.
Results: plasticity rules/data/4_rule_comparison/2_parameters/ (summary.npz is
what the notebook reads).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(FOLDER / "common"))

OUT = FOLDER / "data" / "4_rule_comparison" / "2_parameters"
RULE_PARAMETERS = FOLDER / "data" / "3_trained_networks" / "01_weight_distributions" / "rule_parameters.json"
DUMMY = dict(
    n_in=200,
    rate_in_hz=10.0,  # like a bright MNIST pixel (PING's inputs reach 14 Hz)
    n_inh=50,
    rate_inh_hz=20.0,
    n_e=100,
    tau_ampa_ms=2.0,
    tau_gaba_ms=6.0,
    dt_ms=0.1,
    chunk_s=0.5,
    snapshots_s=(0.0, 2.5, 5.0, 7.5, 10.0),
    seed=4000,
)
ISI_EDGES_MS = np.logspace(0, np.log10(2000), 41)  # as common/measures.py


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------


def sweeps(params):
    """The parameter sweeps, around PING's own rule parameters."""
    vr, gu = params["vanrossum"], params["gutig"]
    return {
        "vr_tau": dict(column="vanrossum", param="tau_ms", label="STDP window τ (ms)", short="τ",
                       values=[10.0, vr["tau_ms"], 40.0], variants=("vr", "vr_ads"), default=vr["tau_ms"]),
        "vr_sigma": dict(column="vanrossum", param="sigma", label="noise σ (× PING's)", short="σ ×",
                         values=[0.0, vr["sigma"], 2 * vr["sigma"]], variants=("vr", "vr_ads"),
                         default=vr["sigma"], display_scale=1.0 / vr["sigma"]),
        "gutig_mu": dict(column="gutig", param="mu", label="μ (fixed point kept at w*)", short="μ",
                         values=[0.005, gu["mu"], 0.2, 1.0], variants=("gutig",), default=gu["mu"]),
        "gutig_alpha": dict(column="gutig", param="alpha", label="α (μ = PING's)", short="α",
                            values=[1.02, gu["alpha"], 1.10], variants=("gutig",), default=gu["alpha"]),
        "ca_cpost": dict(column="calcium", param="c_post_scale", label="C_post (× fit)", short="C_post ×",
                         values=[0.6, 0.8, 1.0, 1.2], variants=("calcium",), default=1.0),
        "ca_cpre": dict(column="calcium", param="c_pre_scale", label="C_pre (× fit)", short="C_pre ×",
                        values=[0.5, 1.0, 1.5], variants=("calcium",), default=1.0),
    }


def condition_list(params):
    """Unique conditions (variant + settings) and, per sweep, the condition of each value."""
    specs, index, members = [], {}, {}
    vr, gu = params["vanrossum"], params["gutig"]
    for name, sw in sweeps(params).items():
        members[name] = {}
        for variant in sw["variants"]:
            ids = []
            for value in sw["values"]:
                setting = {}
                if variant in ("vr", "vr_ads"):
                    setting = dict(tau_ms=vr["tau_ms"], sigma=vr["sigma"])
                    setting[sw["param"]] = value
                elif variant == "gutig":
                    if sw["param"] == "mu":
                        setting = dict(mu=value, keep_fixed_point=True)
                    else:
                        setting = dict(mu=gu["mu"], alpha=value)
                else:
                    setting = dict(c_post_scale=1.0, c_pre_scale=1.0)
                    setting[sw["param"]] = value
                if variant == "gutig" and setting.get("keep_fixed_point") and abs(value - gu["mu"]) < 1e-12:
                    setting = dict(mu=gu["mu"], alpha=gu["alpha"])  # PING's own = the alpha sweep's 1.05
                key = json.dumps([variant, setting], sort_keys=True)
                if key not in index:
                    index[key] = len(specs)
                    specs.append(dict(cid=f"c{len(specs):02d}", variant=variant, setting=setting))
                ids.append(specs[index[key]]["cid"])
            members[name][variant] = ids
    return specs, members


def make_rule(spec, params, w0, goals_hz, seed):
    """The snnlab plasticity rule of one condition (PING's parameters + its setting)."""
    import calcium_rule
    import network_rules as nr

    variant, s = spec["variant"], spec["setting"]
    vr, gu, ca, sc = params["vanrossum"], params["gutig"], params["calcium"], params["scaling"]
    common = dict(existing_only=True, seed=seed)
    if variant in ("vr", "vr_ads"):
        if variant == "vr_ads":
            common.update(sc, homeostasis="cell", goals_hz=[float(g) for g in goals_hz])
        return nr.vanrossum(c_p_us=vr["c_p_us"], c_d=vr["c_d"], tau_ms=s["tau_ms"], w_max_us=vr["w_max_us"],
                            sigma=s["sigma"], pairing=vr["pairing"], **common)
    if variant == "gutig":
        w_hat, w_max, mu = gu["w_hat_star"], gu["w_max_us"], s["mu"]
        if "alpha" in s:
            alpha, lam = s["alpha"], gu["lam"]
        else:  # keep the fixed point at w*, and the depression per pair at w* (as PING's lambda)
            alpha = ((1 - w_hat) / w_hat) ** mu
            a_minus = vr["c_d"] * params["w_star_us"] / w_hat**mu
            lam = a_minus / (alpha * w_max)
        return nr.gutig(lam=lam, alpha=alpha, mu=mu, tau_ms=gu["tau_ms"], w_max_us=w_max,
                        pairing=gu["pairing"], **common)
    p = dict(ca["params"])
    p["c_post"] = p["c_post"] * s["c_post_scale"]
    p["c_pre"] = p["c_pre"] * s["c_pre_scale"]
    w_max = 1.01 * calcium_rule.reachable_factor(p, ca["rho0"]) * float(w0.max())
    return calcium_rule.rule(p, dt_ms=DUMMY["dt_ms"], w_max_us=w_max, rho0=ca["rho0"])


def effective_gutig(spec, params):
    """(mu, alpha, lambda) a Gütig condition runs with (for the notebook's legends)."""
    gu, vr = params["gutig"], params["vanrossum"]
    s = spec["setting"]
    if "alpha" in s:
        return s["mu"], s["alpha"], gu["lam"]
    w_hat, mu = gu["w_hat_star"], s["mu"]
    alpha = ((1 - w_hat) / w_hat) ** mu
    lam = vr["c_d"] * params["w_star_us"] / w_hat**mu / (alpha * gu["w_max_us"])
    return mu, alpha, lam


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------


def load_ping():
    """PING's rule parameters and the statistics of its trained X->E weights."""
    import trained_networks as tn

    _, _, _, weights = tn.load_cell(tn.CELLS["ping"])
    w = weights["W_ff.0"].numpy().astype(np.float64)
    existing = w[w > 0]
    if RULE_PARAMETERS.is_file():
        params = json.loads(RULE_PARAMETERS.read_text())["ping"]
    else:  # notebook 3.1 not run: compute them as it does
        pixels, _ = tn.load_mnist()
        rates = tn.pixel_rates(pixels, np.arange(len(pixels)), dict(input_rate_hz=json.loads(
            (tn.BANK / "export" / tn.CELLS["ping"] / "config.json").read_text())["input_rate"]))
        params = tn.rule_parameters(w, rates)
    return params, dict(mean_existing=float(existing.mean()), sd_existing=float(existing.std()),
                        max=float(w.max()), zero_fraction=float((w == 0).mean()))


def initial_weights(mean, sd, w_cap, cfg):
    """Normal weights [n_in, n_e] with PING's mean and SD; non-positive draws redrawn."""
    rng = np.random.default_rng(cfg["seed"])
    w = rng.normal(mean, sd, (cfg["n_in"], cfg["n_e"]))
    while (bad := (w <= 0) | (w >= w_cap)).any():
        w[bad] = rng.normal(mean, sd, bad.sum())
    return w


def chunk_inputs(index, cfg):
    """Input spikes of one chunk; the same in every process (seeded by chunk index)."""
    rng = np.random.default_rng([cfg["seed"], index])
    steps = int(round(cfg["chunk_s"] * 1000 / cfg["dt_ms"]))
    p_in = cfg["rate_in_hz"] * cfg["dt_ms"] / 1000.0
    p_inh = cfg["rate_inh_hz"] * cfg["dt_ms"] / 1000.0
    return rng.random((steps, cfg["n_in"])) < p_in, rng.random((steps, cfg["n_inh"])) < p_inh


def build(names, cfg, tag):
    """One population of E cells per condition, all driven by the same inputs."""
    import ping_tools as pt
    from snnlab import lang

    net = lang.Network(f"rule_comparison_{tag}", dt=cfg["dt_ms"] * lang.ms)
    exc = net.input("exc", shape=("time", "batch", cfg["n_in"]), signal_type="spikes", unit="spike")
    inh = net.input("inh", shape=("time", "batch", cfg["n_inh"]), signal_type="spikes", unit="spike")
    for name in names:
        pop = net.population(name, size=cfg["n_e"], neuron=pt.e_cell())
        common = dict(weight=lang.Constant(0.0), initialization_scaling="direct",
                      constraint=lang.NonNegative(), delay=0 * lang.ms)
        net.connect(exc, pop.excitatory, name=f"x_{name}",
                    synapse=lang.AMPA(tau=cfg["tau_ampa_ms"] * lang.ms), **common)
        net.connect(inh, pop.inhibitory, name=f"i_{name}",
                    synapse=lang.GABA(tau=cfg["tau_gaba_ms"] * lang.ms), **common)
        net.output(f"{name}_count", lang.reduce(pop.spikes, operation="sum", over="time", name=f"{name}_counts"))
    return lang.compile(net)


def simulate(names, w0, w_inh, cfg, seconds, *, rules=None, tag, scratch, label="", snapshots=True):
    """Run populations ``names`` for ``seconds``; spikes, weight summaries, snapshots.

    w_inh: one inhibitory weight per population (uS). rules: {name: rule} for the
    plastic ones. Returns {name: dict of arrays}.
    """
    import snn_tools as st
    from snnlab.plasticity import Plasticity

    rules = rules or {}
    bundle = build(names, cfg, tag)
    weights = {}
    for name, wi in zip(names, w_inh, strict=True):
        weights[f"x_{name}.weight"] = w0
        weights[f"i_{name}.weight"] = np.full((cfg["n_inh"], cfg["n_e"]), float(wi))
    scratch.mkdir(parents=True, exist_ok=True)
    ckpt = st.write_checkpoint(bundle, weights, scratch / f"{tag}.pth")
    plastic = tuple(f"x_{n}" for n in names if n in rules)
    plasticity = Plasticity(rules={f"x_{n}": r for n, r in rules.items()}) if rules else None
    traj = st.Trajectory(bundle, cfg["dt_ms"], plasticity=plasticity, checkpoint=ckpt, plastic=plastic,
                         record=tuple(names), sizes=dict.fromkeys(names, cfg["n_e"]))
    n_chunks = int(round(seconds / cfg["chunk_s"]))
    snap_at = {int(round(t / cfg["chunk_s"])) for t in cfg["snapshots_s"] if t <= seconds + 1e-9} if snapshots else set()
    rec = {n: dict(t=[], cell=[], w_mean=[w0.mean()], w_sd=[w0.std()], w_corr=[1.0], w_absdiff=[0.0],
                   snaps={0: w0.astype(np.float32)} if 0 in snap_at else {}) for n in names}
    started = time.perf_counter()
    for c in range(n_chunks):
        exc, inh = chunk_inputs(c, cfg)
        chunk = traj.advance({"exc": exc, "inh": inh})
        for n in names:
            steps, cells = np.nonzero(chunk.spikes[n])
            rec[n]["t"].append(((chunk.start_step + steps) * cfg["dt_ms"]).astype(np.float32))
            rec[n]["cell"].append(cells.astype(np.int16))
            if n in rules:
                w = chunk.weights[f"x_{n}"]
                rec[n]["w_mean"].append(w.mean())
                rec[n]["w_sd"].append(w.std())
                rec[n]["w_corr"].append(float(np.corrcoef(w.ravel(), w0.ravel())[0, 1]))
                rec[n]["w_absdiff"].append(float(np.abs(w - w0).mean() / w0.mean()))
                if c + 1 in snap_at:
                    rec[n]["snaps"][c + 1] = w.astype(np.float32)
        if c == 0 or (c + 1) % 4 == 0 or c + 1 == n_chunks:
            spent = time.perf_counter() - started
            rates = [len(np.concatenate(rec[n]["t"])) / cfg["n_e"] / ((c + 1) * cfg["chunk_s"]) for n in names]
            print(f"  {label} {(c + 1) * cfg['chunk_s']:5.1f}/{seconds:.0f} s: "
                  f"E {np.min(rates):5.1f}-{np.max(rates):5.1f} Hz | "
                  f"{spent / 60:4.1f} min ({traj.per_step_ms():.2f} ms/step), "
                  f"about {spent / (c + 1) * (n_chunks - c - 1) / 60:4.1f} min left", flush=True)
    out = {}
    for n in names:
        r = rec[n]
        out[n] = dict(
            t_ms=np.concatenate(r["t"]),
            cell=np.concatenate(r["cell"]),
            w_mean=np.array(r["w_mean"]),
            w_sd=np.array(r["w_sd"]),
            w_corr=np.array(r["w_corr"]),
            w_absdiff=np.array(r["w_absdiff"]),
            snap_chunks=np.array(sorted(r["snaps"])),
            **{f"snap_{k:03d}": v for k, v in r["snaps"].items()},
        )
    return out, traj.per_step_ms()


def calibrate(w0, cfg, target_hz, scratch):
    """Inhibitory weight that puts the frozen network at ``target_hz`` (2-s probes)."""
    g_exc = cfg["n_in"] * w0.mean() * cfg["rate_in_hz"] * cfg["tau_ampa_ms"] / 1000.0  # uS
    # inhibition that would hold the mean voltage near -52 mV (rest -65, E_exc 0, E_inh -80)
    g_ref = max((0.05 * (-65 + 52) + g_exc * (0 + 52)) / (52 - 80) * -1, 1e-4)
    w_ref = g_ref / (cfg["n_inh"] * cfg["rate_inh_hz"] * cfg["tau_gaba_ms"] / 1000.0)
    scales = np.array([0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 2.8, 4.0])
    names = [f"cal{k}" for k in range(len(scales))]
    res, _ = simulate(names, w0, w_ref * scales, cfg, 2.0, tag="calibration", scratch=scratch,
                      label="calibration", snapshots=False)
    rates = np.array([len(res[n]["t_ms"]) / cfg["n_e"] / 2.0 for n in names])
    order = np.argsort(scales)
    ok = rates > 0
    if not ok.any() or rates.max() < target_hz or rates[ok].min() > target_hz:
        raise RuntimeError(f"calibration cannot reach {target_hz} Hz: rates {rates.round(1)} at scales {scales}")
    # rates fall with inhibition: interpolate log(rate) against log(scale)
    x, y = np.log(scales[order][ok[order]]), np.log(rates[order][ok[order]])
    scale = float(np.exp(np.interp(np.log(target_hz), y[::-1], x[::-1])))
    return w_ref * scale, dict(scales=scales.tolist(), rates=rates.tolist(), w_ref=w_ref, scale=scale)


# ---------------------------------------------------------------------------
# Workers and the summary for the notebook
# ---------------------------------------------------------------------------


def _group_job(group, specs, params, w0, w_inh, goals, cfg, seconds, threads):
    import network_rules as nr
    import torch

    torch.set_num_threads(threads)
    names = [s["cid"] for s in specs]
    rules = {}
    for s in specs:
        seed = cfg["seed"] + 100 + int(s["cid"][1:])
        nr.reset_noise(seed)
        rules[s["cid"]] = make_rule(s, params, w0, goals, seed)
    tick = time.perf_counter()
    res, ms_step = simulate(names, w0, [w_inh] * len(names), cfg, seconds, rules=rules, tag=f"group_{group}",
                            scratch=OUT / "scratch", label=group)
    arrays = {}
    for cid, d in res.items():
        for key, value in d.items():
            arrays[f"{cid}__{key}"] = value
    np.savez_compressed(OUT / f"group_{group}.npz", **arrays)
    return group, (time.perf_counter() - tick) / 60, ms_step


def summarise(result, cfg, seconds):
    """What the notebook plots, for one population."""
    n_e = cfg["n_e"]
    t, cell = result["t_ms"].astype(float), result["cell"].astype(int)
    bin_ms = 250.0
    edges = np.arange(0, seconds * 1000 + bin_ms, bin_ms)
    rate = np.histogram(t, edges)[0] / n_e / (bin_ms / 1000)
    half = t >= seconds * 500  # second half: the rule has acted
    isis, cvs = [], []
    for c in range(n_e):
        tc = np.sort(t[half & (cell == c)])
        d = np.diff(tc)
        if d.size:
            isis.append(d)
        if d.size >= 3:
            cvs.append(d.std() / d.mean())
    isis = np.concatenate(isis) if isis else np.empty(0)
    cell_rate = np.bincount(cell[half], minlength=n_e) / (seconds / 2)
    out = dict(
        rate_t_s=(edges[:-1] + bin_ms / 2) / 1000,
        rate_hz=rate,
        isi_hist=np.histogram(isis, ISI_EDGES_MS)[0],
        isi_cv=float(np.mean(cvs)) if cvs else np.nan,
        isi_median_ms=float(np.median(isis)) if isis.size else np.nan,
        cell_rate_hz=cell_rate,
        mean_rate_second_half=float(cell_rate.mean()),
    )
    for key in ("w_mean", "w_sd", "w_corr", "w_absdiff"):
        if key in result:
            out[key] = result[key]
    if "snap_chunks" in result and len(result["snap_chunks"]):
        w_edges = np.linspace(0, 0.25, 101)
        out["snap_t_s"] = result["snap_chunks"] * cfg["chunk_s"]
        out["w_edges"] = w_edges
        out["w_hist"] = np.stack([np.histogram(result[f"snap_{k:03d}"], w_edges)[0] for k in result["snap_chunks"]])
        out["w_snap_mean"] = np.array([result[f"snap_{k:03d}"].mean() for k in result["snap_chunks"]])
        out["w_snap_sd"] = np.array([result[f"snap_{k:03d}"].std() for k in result["snap_chunks"]])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--target-hz", type=float, default=18.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="1 s, to check the pipeline")
    args = parser.parse_args()
    seconds = 1.0 if args.smoke else args.seconds
    threads = args.threads or max(1, (os.cpu_count() or 2) // args.workers)
    cfg = dict(DUMMY)
    cfg["snapshots_s"] = tuple(sorted({0.0, seconds / 4, seconds / 2, 3 * seconds / 4, seconds}))
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    params, ping_w = load_ping()
    w0 = initial_weights(params["w_star_us"], ping_w["sd_existing"], params["gutig"]["w_max_us"], cfg)
    print(f"PING: w* {params['w_star_us']:.4f} uS, existing weights {ping_w['mean_existing']:.4f} ± "
          f"{ping_w['sd_existing']:.4f} uS; dummy X->E {w0.mean():.4f} ± {w0.std():.4f} uS", flush=True)

    import torch

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    w_inh, cal = calibrate(w0, cfg, args.target_hz, OUT / "scratch")
    print(f"calibration: inhibitory weight {w_inh * 1000:.2f} nS per synapse "
          f"(rates {np.round(cal['rates'], 1)} Hz at scales {cal['scales']})", flush=True)
    frozen, _ = simulate(["frozen"], w0, [w_inh], cfg, seconds, tag="frozen", scratch=OUT / "scratch",
                         label="frozen", snapshots=False)
    frozen = frozen["frozen"]
    goals = np.bincount(frozen["cell"].astype(int), minlength=cfg["n_e"]) / seconds
    print(f"frozen: E {goals.mean():.1f} Hz (cells {goals.min():.1f}-{goals.max():.1f} Hz)", flush=True)

    specs, members = condition_list(params)
    groups = {
        "vr": [s for s in specs if s["variant"] == "vr"],
        "vr_ads": [s for s in specs if s["variant"] == "vr_ads"],
        "gutig": [s for s in specs if s["variant"] == "gutig"],
        "calcium": [s for s in specs if s["variant"] == "calcium"],
    }
    print(f"{len(specs)} plastic conditions in {len(groups)} groups, {seconds:.0f} s each", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_group_job, g, s, params, w0, w_inh, goals, cfg, seconds, threads)
                   for g, s in groups.items()]
        for f in as_completed(futures):
            group, minutes, ms_step = f.result()
            print(f"done: {group} in {minutes:.1f} min ({ms_step:.2f} ms/step)", flush=True)

    # Summary for the notebook
    summary = {"frozen": summarise(frozen, cfg, seconds)}
    for g, members_g in groups.items():
        with np.load(OUT / f"group_{g}.npz") as data:
            for s in members_g:
                cid = s["cid"]
                res = {k.split("__", 1)[1]: data[k] for k in data.files if k.startswith(cid + "__")}
                summary[cid] = summarise(res, cfg, seconds)
    arrays = {f"{cid}__{k}": v for cid, d in summary.items() for k, v in d.items()}
    np.savez_compressed(OUT / "summary.npz", **arrays)
    for s in specs:
        if s["variant"] == "gutig":
            mu, alpha, lam = effective_gutig(s, params)
            s["effective"] = dict(mu=mu, alpha=alpha, lam=lam)
    meta = dict(
        seconds=seconds,
        dummy=cfg,
        target_hz=args.target_hz,
        calibration=cal,
        w_inh_us=w_inh,
        frozen_rate_hz=float(goals.mean()),
        ping_weights=ping_w,
        initial_weights=dict(mean=float(w0.mean()), sd=float(w0.std()), min=float(w0.min()), max=float(w0.max())),
        params=params,
        sweeps=sweeps(params),
        conditions=specs,
        members=members,
        minutes=(time.perf_counter() - started) / 60,
        finished=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    (OUT / "summary.json").write_text(json.dumps(meta, indent=1, default=float))
    print(f"part 2 done in {meta['minutes']:.1f} min -> {OUT / 'summary.npz'}", flush=True)


if __name__ == "__main__":
    main()
