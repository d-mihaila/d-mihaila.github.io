"""Part 1: each rule's own paper figures, with the papers' parameters.

    van Rossum et al. (2000)   Fig. 2a, 2c (multiplicative noise fitted to Bi & Poo)
                               Fig. 5 a, b, c (STDP only / STDP + ADS)
    Gütig et al. (2003)        Fig. 1A, Fig. 2 A, B, C
    Graupner & Brunel (2012)   Fig. 2 B (with 2A's traces and 2C's DP curve)
    extra                      where each rule moves a synapse in 10 s against the
                               pre and post rate, at the trained PING and COBA
                               networks' parameters (mean-field, no simulation)

NumPy only (paper_models.py); snnlab is not needed. Results go to
``plasticity rules/data/4_rule_comparison/1_papers/<preset>/``; the notebook
rule_comparison.ipynb plots them.

From the repository root:

    uv run python "plasticity rules/4_rule_comparison/run_1_papers.py"                  # paper preset
    uv run python "plasticity rules/4_rule_comparison/run_1_papers.py" --preset quick   # 10x faster rules, ~2 min

Presets
    paper   the papers' learning rates and durations: van Rossum Fig. 5 runs its
            15,000 s; Gütig's neurons learn with lambda = 0.001 (0.003 for mu = 0
            in Fig. 2A) for 20,000 s (linear neuron) and 10,000 s (integrate-and-fire).
            About 20-40 min with --workers 5 (the integrate-and-fire neurons are
            the longest job; mu = 0 near alpha = 1 converges slowest).
    quick   every learning rate x10 (van Rossum's ADS too) and durations /10
            (/17 for the integrate-and-fire neurons).
            The same figures in ~5 min; Gütig's small-mu points then sit above the
            lines (larger weight noise, see the notebook).
    smoke   seconds-long runs that only check the pipeline (not for reading).

Options: --preset paper|quick|smoke, --workers N (default 5), --parts ... (default all).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))

import paper_models as pm  # noqa: E402
import plasticity_reference as ref  # noqa: E402

FOLDER = HERE.parent
OUT_ROOT = FOLDER / "data" / "4_rule_comparison" / "1_papers"
RULE_PARAMETERS = (
    FOLDER / "data" / "3_trained_networks" / "01_weight_distributions" / "rule_parameters.json"
)
PARTS = ("vr_fig2", "vr_fig5", "gutig_fig1", "gutig_fig2a", "gutig_fig2bc", "gb_fig2", "maps")
PRESETS = {
    "paper": dict(
        vr_fig5=dict(phase_s=5000.0, k=1.0),
        gutig_linear=dict(lam=0.001, lam_additive=0.003, seconds=20000.0, record_s=100.0),
        gutig_if=dict(lam=0.001, seconds=10000.0, record_s=50.0),
    ),
    "quick": dict(
        vr_fig5=dict(phase_s=500.0, k=10.0),
        gutig_linear=dict(lam=0.01, lam_additive=0.03, seconds=2000.0, record_s=20.0),
        gutig_if=dict(lam=0.01, seconds=600.0, record_s=10.0),
    ),
    # Only checks that everything runs and saves (about 30 s); not for reading.
    "smoke": dict(
        vr_fig5=dict(phase_s=30.0, k=10.0),
        gutig_linear=dict(lam=0.01, lam_additive=0.03, seconds=100.0, record_s=10.0),
        gutig_if=dict(lam=0.01, seconds=10.0, record_s=1.0),
    ),
}
SEED = 2000


def _save(out, name, arrays, meta=None):
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{name}.npz", **{k: np.asarray(v) for k, v in arrays.items()})
    if meta is not None:
        (out / f"{name}.json").write_text(json.dumps(meta, indent=1, default=float))
    print(f"saved {out / name}.npz", flush=True)


# ---------------------------------------------------------------------------
# Fast parts (seconds), computed in the main process
# ---------------------------------------------------------------------------


def vr_fig2(out):
    """Fig. 2a (data and fits) and Fig. 2c (60 pairings with multiplicative noise)."""
    rng = np.random.default_rng(SEED)
    csv = HERE / "paper_data" / "vanrossum2000_fig2a_bi_poo_1998.csv"
    rows = [r.split(",") for r in csv.read_text().splitlines() if r and not r.startswith(("#", "protocol"))]
    proto = np.array([r[0] for r in rows])
    size = np.array([float(r[1]) for r in rows])
    change = np.array([float(r[2]) for r in rows])
    grid = np.geomspace(10, 3000, 200)
    fit_p, fit_d = pm.vr_fig2_fit(grid, **pm.VR_FIG2)
    sizes = np.geomspace(20, 3000, 36)  # as the regularly spaced sizes of Fig. 2b/c
    sim_p, sim_d = pm.vr_fig2_simulate(sizes, rng, **pm.VR_FIG2)
    # Spread around the fits: data vs the model at the data's sizes (2000 repeats).
    pot, dep = proto == "potentiation", proto == "depression"
    data_fit_p, _ = pm.vr_fig2_fit(size[pot], **pm.VR_FIG2)
    _, data_fit_d = pm.vr_fig2_fit(size[dep], **pm.VR_FIG2)
    rep_p, _ = pm.vr_fig2_simulate(np.tile(size[pot], (2000, 1)), rng, **pm.VR_FIG2)
    _, rep_d = pm.vr_fig2_simulate(np.tile(size[dep], (2000, 1)), rng, **pm.VR_FIG2)
    arrays = dict(
        data_protocol=proto,
        data_size_pa=size,
        data_change=change,
        grid_pa=grid,
        fit_potentiation=fit_p,
        fit_depression=fit_d,
        sim_size_pa=sizes,
        sim_potentiation=sim_p,
        sim_depression=sim_d,
        sd_data_potentiation=np.std(change[pot] - data_fit_p),
        sd_data_depression=np.std(change[dep] - data_fit_d),
        sd_model_potentiation=np.mean(np.std(rep_p - data_fit_p[None, :], axis=1)),
        sd_model_depression=np.mean(np.std(rep_d - data_fit_d[None, :], axis=1)),
    )
    _save(out, "vr_fig2", arrays, dict(parameters=pm.VR_FIG2))


def gutig_fig1(out):
    w = np.linspace(0, 1, 401)
    f_plus, f_minus = [], []
    for mu in pm.GUTIG_FIG1_MU:
        fp, fm = pm.gutig_update_functions(w, mu, alpha=1.0)
        f_plus.append(fp)
        f_minus.append(fm)
    _save(out, "gutig_fig1", dict(w=w, mus=np.array(pm.GUTIG_FIG1_MU), f_plus=f_plus, f_minus=f_minus))


def gb_fig2(out):
    """Fig. 2A traces, Fig. 2B time above thresholds and rho_bar, Fig. 2C's DP curve."""
    p = ref.GB_TABLE_S1["DP"]
    t = np.arange(-50.0, 100.0, 0.05)
    traces = np.array([pm.gb_pair_calcium(dt, p, t) for dt in (-20.0, 20.0)])
    dts = np.arange(-100.0, 100.01, 0.5)
    a_p, a_d, rho_bar, tau_eff = pm.gb_fig2b(p, dts)
    change_noise = pm.gb_stdp_curve(p, a_p, a_d)
    change_free = pm.gb_stdp_curve(p, a_p, a_d, sigma=0.0)
    # The set the networks use (cortical slices, SI Table S2) under Poisson firing.
    cortical = ref.GB_TABLE_S2["cortical_slices"]
    rates = np.array([0.5, 1, 2, 3, 5, 7.5, 10, 12.5, 15, 20, 25, 30, 40, 50])
    poisson_paper, poisson_network = pm.gb_poisson_curve(cortical, rates, seconds=10.0,
                                                         rng=np.random.default_rng(SEED))
    arrays = dict(
        poisson_rates=rates,
        poisson_paper=poisson_paper,
        poisson_network=poisson_network,
        t_ms=t,
        trace_dt=np.array([-20.0, 20.0]),
        traces=traces,
        dts_ms=dts,
        alpha_p=a_p,
        alpha_d=a_d,
        rho_bar=rho_bar,
        change=change_noise,
        change_no_noise=change_free,
    )
    meta = dict(parameters=p, set="DP (SI Table S1)", poisson_set="cortical_slices (SI Table S2)",
                poisson_parameters=cortical, poisson_seconds=10.0)
    _save(out, "gb_fig2", arrays, meta)


def maps(out):
    """Expected change of one synapse after 10 s against pre and post rate."""
    if not RULE_PARAMETERS.is_file():
        print(f"skipping the rule maps: {RULE_PARAMETERS} not found (run notebook 3.1)")
        return
    params = json.loads(RULE_PARAMETERS.read_text())
    rates_pre = np.array([0.5, 1, 2, 3, 5, 7.5, 10, 14, 20, 30, 40])
    rates_post = np.array([1, 2, 5, 10, 15, 20, 30, 40, 60, 80])
    arrays = dict(rates_pre=rates_pre, rates_post=rates_post)
    for net in ("ping", "coba"):
        tick = time.perf_counter()
        m = pm.rule_maps(params[net], rates_pre, rates_post, seconds=10.0, rng=np.random.default_rng(SEED))
        for key, value in m.items():
            arrays[f"{net}_{key}"] = value
        print(f"rule maps {net}: {time.perf_counter() - tick:.1f} s", flush=True)
    _save(out, "maps", arrays, dict(parameters=params, seconds=10.0))


# ---------------------------------------------------------------------------
# Long parts, run in parallel processes
# ---------------------------------------------------------------------------


def _job(name, preset, out):
    cfg = PRESETS[preset]
    tick = time.perf_counter()
    if name in ("vr_fig5_stdp", "vr_fig5_ads"):
        c = cfg["vr_fig5"]
        result = pm.vr_fig5_run(
            ads=name.endswith("ads"),
            seed=SEED + (2 if name.endswith("ads") else 1),
            phase_s=c["phase_s"],
            k_stdp=c["k"],
            k_ads=c["k"],
            record_s=1.0,
            snapshot_s=10.0 if c["k"] == 1 else 1.0,
            label=name.split("_")[-1],
        )
        _save(out, name, result, dict(neuron=pm.VR_NEURON, rule=pm.VR_RULE, scaling=pm.VR_SCALING, preset=c))
    elif name == "gutig_fig2a":
        c, a = cfg["gutig_linear"], pm.GUTIG_FIG2A
        mus, rates = (x.ravel() for x in np.meshgrid(a["mus"], a["rates"], indexing="ij"))
        lams = np.where(mus == 0, c["lam_additive"], c["lam"])
        result = pm.gutig_linear_run(
            mus, np.full(mus.size, a["alpha"]), rates.astype(float), lams,
            n_syn=a["n_syn"], seconds=c["seconds"], record_s=c["record_s"], seed=SEED + 3, label="2A",
        )
        grid = np.linspace(10, 40, 61)
        theory = np.array([pm.gutig_linear_rate_theory(grid, mu, a["alpha"], a["n_syn"]) for mu in a["mus"]])
        result.update(mus=mus, rates=rates, lams=lams, theory_rates=grid, theory=theory)
        _save(out, name, result, dict(figure=a, preset=c))
    elif name in ("gutig_fig2b", "gutig_fig2c"):
        c, a = cfg["gutig_if"], pm.GUTIG_FIG2BC
        if name == "gutig_fig2b":
            mus, rates = (x.ravel() for x in np.meshgrid(a["mus"], a["rates"], indexing="ij"))
            alphas = np.full(mus.size, a["alpha_b"])
        else:
            mus, alphas = (x.ravel() for x in np.meshgrid(a["mus"], a["alphas"], indexing="ij"))
            rates = np.full(mus.size, a["rate_c"])
        result = pm.gutig_if_run(
            mus, alphas, rates.astype(float), np.full(mus.size, c["lam"]),
            seconds=c["seconds"], record_s=c["record_s"], seed=SEED + (4 if name.endswith("b") else 5),
            label=name[-2:].upper(),
        )
        result.update(mus=mus, rates=rates, alphas=alphas)
        figure = {k: list(np.atleast_1d(v)) for k, v in a.items()}
        _save(out, name, result, dict(figure=figure, neuron=pm.GUTIG_IF, preset=c))
    return name, (time.perf_counter() - tick) / 60


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--preset", choices=list(PRESETS), default="paper")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    args = parser.parse_args()
    out = OUT_ROOT / args.preset
    started = time.perf_counter()
    print(f"part 1, preset {args.preset} -> {out}", flush=True)
    jobs = []
    if "vr_fig5" in args.parts:
        jobs += ["vr_fig5_stdp", "vr_fig5_ads"]
    if "gutig_fig2a" in args.parts:
        jobs += ["gutig_fig2a"]
    if "gutig_fig2bc" in args.parts:
        jobs += ["gutig_fig2b", "gutig_fig2c"]
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs) or 1))) as pool:
        futures = [pool.submit(_job, j, args.preset, out) for j in jobs]
        # the fast parts meanwhile, in this process
        for name, fn in (("vr_fig2", vr_fig2), ("gutig_fig1", gutig_fig1), ("gb_fig2", gb_fig2), ("maps", maps)):
            if name in args.parts:
                fn(out)
        for f in as_completed(futures):
            name, minutes = f.result()
            print(f"done: {name} in {minutes:.1f} min", flush=True)
    meta = dict(
        preset=args.preset,
        settings=PRESETS[args.preset],
        minutes=(time.perf_counter() - started) / 60,
        finished=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    (out / "run.json").write_text(json.dumps(meta, indent=1))
    print(f"part 1 done in {meta['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
