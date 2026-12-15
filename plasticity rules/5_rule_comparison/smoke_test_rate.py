"""Smoke test: is Gütig's stability in PING about the gamma clock or about the rate cap? 50-s runs.

Part 5 found Gütig λ×1 harmless in PING (accuracy 88 % after 200 s) and harmful in COBA (55 %). Two explanations:

  (a) timing: in PING the E cells fire in volleys set by the gamma cycle (14 ms), not by single inputs. With
      τ_STDP = 20 ms, about one cycle, each input spike is paired forward with the next volley and backward with the
      previous one, and for inputs at random phases the two cancel.
  (b) rate: PING's inhibition caps the E rate, so Gütig's potentiation cannot run away; COBA has no brake.

The test, 50 s each (the first 50-s piece of part 5's machinery, from the trained weights):

  gutig_tau5, gutig_tau10, gutig_tau40   Gütig λ×1 at w*, the STDP time constant 5 / 10 / 40 ms instead of 20 ms,
                                         PING and COBA. λ is rescaled by 20 / τ so that the area of the window
                                         (λ · 2τ) stays the same: every rule gets the same total change for
                                         pairs spread evenly over Δt; only which Δt count changes (--match peak:
                                         λ unchanged, the same step at Δt -> 0 instead).
  gutig_ads                              Gütig λ×1 at w*, τ = 20 ms, + van Rossum's ADS ×100 (SMOKE_K_ADS: this test
                                         keeps the x100 it ran with; part 5's runs use x10 since 11 Dec 2026) (each E cell held at
                                         its frozen rate), COBA only: rate control without gamma or inhibition.

  τ = 20 ms (Gütig λ×1 · w*) and the frozen network are part 5's runs: their first 50 s are read from part 5's record
  (the same stream, machinery and first piece).

  Since the matching (11 Dec 2026) part 5's rules run in the universal form (All-to-All, 16.8 / 33.7 ms, the matched window). This
  test keeps the Gütig rule it ran with on 7 Dec (gutig_7dec: restricted pairing, 20 ms, lambda matched to van Rossum's
  0.03 per pair), so its saved runs stay valid; its tau = 20 ms reference in part 5's record holds only until the new
  gutig__w_star runs replace it.

What each outcome would mean:
  - PING stable at every τ, COBA + ADS keeps its accuracy  -> the rate cap is what kept Gütig harmless (b).
  - PING loses accuracy when τ is shorter than the cycle (5 ms: STDP sees mostly the causal pairs just before each
    volley) or longer (40 ms: it averages over cycles), while COBA + ADS keeps its accuracy -> timing matters too.
  - COBA + ADS still loses its accuracy -> rate control is not enough; the pairs themselves (input -> output
    causality) drive the damage.

Run from the repository root (snnlab, like run_plasticity.py; about 3 h with 7 runs side by side):

    uv run python "plasticity rules/5_rule_comparison/smoke_test_rate.py" --smoke   # 2 s per run: checks the pipeline
    caffeinate -i uv run python "plasticity rules/5_rule_comparison/smoke_test_rate.py"

Segments and accuracy tests are cached in part 5's cache (data/5_rule_comparison/runs/cache/<mode>/<network>/
gutig_tau5__0-50s.npz, ...), so a stopped run restarts where it stopped. The summary goes to
data/5_rule_comparison/smoke_test_rate/<network>.npz/.json and weights_<network>.npz. Then open
smoke_test_rate.ipynb (NumPy and Matplotlib only).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_io as io  # noqa: E402
import parameters as P  # noqa: E402

NETS = io.NETWORKS
TAU_REF = 20.0  # part 5's τ_STDP
TAUS = (5.0, 10.0, 40.0)  # new; 20 ms comes from part 5
OUT = io.DATA / "smoke_test_rate"
GAMMA_PERIOD_MS = P.WINDOW_MS  # PING's median I-burst interval, 14.4 ms


def variant_name(tau=None, ads=False):
    return "gutig_ads" if ads else f"gutig_tau{tau:g}"


def jobs_default():
    return [(n, variant_name(t)) for n in NETS for t in TAUS] + [("coba", variant_name(ads=True))]


SMOKE_K_ADS = 100.0  # this test ran on 7 Dec 2026 with ADS x100 (parameters.K_ADS then); kept, so its saved runs stay valid


def smoke_ads():
    """van Rossum's ADS at x SMOKE_K_ADS, as parameters.ads() but with this test's own speed-up."""
    k = SMOKE_K_ADS
    return dict(P.ads(), tau_rate_ms=P.PAPER_ADS["tau_rate_ms"] / k, beta=P.PAPER_ADS["beta"] * k,
                gamma=P.PAPER_ADS["gamma"] * k**2)


def gutig_7dec(network):
    """Part 5's Gütig λ×1 at w* as it ran on 7 Dec 2026: alpha = 1.05, mu puts the fixed point at w*, lambda makes
    the depression per pair at w* van Rossum's 0.003 x 10, tau = 20 ms on both sides, restricted pairing."""
    w_t, w_max = P.w_star(network), P.w_max_trained(network)
    w_hat, alpha = w_t / w_max, 1.05
    mu = math.log(alpha) / math.log((1 - w_hat) / w_hat)
    lam = P.PAPER_VR["c_d"] * P.K_STDP * w_t / (alpha * w_max * w_hat**mu)
    return dict(lam=lam, lam_factor=1.0, alpha=alpha, mu=mu, tau_ms=TAU_REF, w_max_us=w_max, w_hat_target=w_hat,
                pairing="restricted", target="w_star", w_target_us=w_t)


def params_for(network, variant, match="area"):
    """Part 5's Gütig λ×1 at w* (as on 7 Dec 2026, gutig_7dec), with τ_STDP changed (and λ rescaled) or with ADS ×100
    added (SMOKE_K_ADS)."""
    base = P.variant_params(network, "gutig__w_star")
    g = gutig_7dec(network)
    base = dict(base, gutig=g)
    out = dict(base, variant=variant, gutig=g)
    if variant == "gutig_ads":
        out.update(homeostasis="cell", scaling=smoke_ads(), label=f"Gütig λ×1 · w* + ADS ×{SMOKE_K_ADS:g} (τ 20 ms)")
        return out
    tau = float(variant.replace("gutig_tau", ""))
    factor = TAU_REF / tau if match == "area" else 1.0
    g.update(tau_ms=tau, lam=g["lam"] * factor, lam_factor=factor, tau_match=match)
    out["label"] = f"Gütig λ×1 · w*, τ_STDP {tau:g} ms" + (f" (λ ×{factor:g}: same window area)" if factor != 1 else "")
    return out


# ---------------------------------------------------------------------------
# Running (needs snnlab; imported only here)
# ---------------------------------------------------------------------------


def _first_segment(rp, mode, exp):
    start, stop = rp.segments(mode, rp.pres_s_of(exp))[0]  # full: 0-50 s (250 presentations); smoke: 0-2 s
    return start, stop


def _job(job):
    mode, network, variant, threads, match, rerun = job
    import torch

    torch.set_num_threads(threads)
    import run_plasticity as rp

    r7, tn, exp, plan = rp.setup(mode)
    params = params_for(network, variant, match)
    goals = io.load_ads_goals(network) if params["homeostasis"] == "cell" else None
    start, stop = _first_segment(rp, mode, exp)
    result, loaded, seconds = rp.run_segment(r7, tn, exp, mode, plan, network, variant, params, goals, [], start, stop,
                                             simulate=True, rerun=rerun)
    tick = time.perf_counter()
    rp.segment_accuracy(tn, exp, mode, network, variant, result, start, rerun=rerun)
    return dict(network=network, variant=variant, loaded=bool(loaded), minutes=seconds / 60,
                ms_per_step=float(result["ms_per_step"]), accuracy_minutes=(time.perf_counter() - tick) / 60)


def summarise(mode, network, variants, match="area"):
    """Per variant: activity per 1-s block, per-cell rate error per 5-s window, accuracy, and the weights over time."""
    import run_plasticity as rp

    import measures as ms  # common/ (on the path once run_plasticity is imported)
    import speed_match as sm  # 4_rule_comparison/

    r7, tn, exp, plan = rp.setup(mode)
    net = exp.nets[network]
    pres_s = rp.pres_s_of(exp)
    trained = net.w_in.astype(np.float64)
    w_star = P.w_star(network)
    goals = io.load_ads_goals(network)
    active = (trained > 0) & (P.mean_pixel_rates() > 0)[:, None]
    window = int(round(rp.MODES[mode]["rate_window_s"] / pres_s))
    arrays, meta, weights = {}, dict(network=network, mode=mode, w_star_us=w_star, tau_ref_ms=TAU_REF, match=match,
                                     gamma_period_ms=GAMMA_PERIOD_MS, variants={}, skipped=[]), {}
    for v in variants:
        params = params_for(network, v, match)
        g = io.load_ads_goals(network) if params["homeostasis"] == "cell" else None
        start, stop = _first_segment(rp, mode, exp)
        try:
            result, _, _ = rp.run_segment(r7, tn, exp, mode, plan, network, v, params, g, [], start, stop, simulate=False)
            points, pred = rp.segment_accuracy(tn, exp, mode, network, v, result, start, simulate=False)
        except FileNotFoundError as err:
            meta["skipped"].append(f"{v}: {err}")
            continue
        k = f"{v}__"
        for pop, r in ms.presentation_rates(result, io.SIZES).items():
            arrays[k + f"rate_{pop}"] = r
        for name, x in r7._concat_blocks(ms, [result], net.pops).items():
            arrays[k + name] = x
        per_cell = result["per_cell_E"].astype(np.float64)
        nw = len(per_cell) // window
        rate_w = per_cell[: nw * window].reshape(nw, window, -1).sum(axis=1) / (window * pres_s)
        arrays[k + "cell_rate_error"] = np.abs(rate_w - goals).mean(axis=1) / goals.mean()
        t = np.array([b * pres_s for b in points.values()])
        order = np.argsort(t)
        names = list(points)
        arrays[k + "acc_t_s"] = t[order]
        arrays[k + "acc"] = np.array([100 * float(np.mean(pred[names[i]] == exp.test_y)) for i in order])
        snaps = sorted(int(b) for b in result["snapshot_at"])
        st = {"snap_t_s": [], "w_mean": [], "w_rel_abs_change": [], "pull_b": [], "w_hist_log": []}
        for b in snaps:
            w = result[f"w_snapshot_{b:03d}"].astype(np.float64)
            st["snap_t_s"].append(b * pres_s)
            st["w_mean"].append(float(w[trained > 0].mean()))
            st["w_rel_abs_change"].append(float(np.abs(w - trained)[trained > 0].mean() / trained[trained > 0].mean()))
            st["pull_b"].append(sm.pull_and_scatter(trained[active], w[active], w_star)["b"])
            st["w_hist_log"].append(np.histogram(w[trained > 0], bins=tn.HIST_EDGES)[0])
        for name, x in st.items():
            arrays[k + name] = np.array(x)
        weights[f"{v}__w_end"] = result[f"w_snapshot_{snaps[-1]:03d}"].astype(np.float32)
        meta["variants"][v] = dict(label=params["label"], params=params, end_s=len(per_cell) * pres_s)
    arrays["weight_edges_log"] = tn.HIST_EDGES
    weights["w_trained"] = trained.astype(np.float32)
    folder = OUT / ("smoke" if mode == "smoke" else "")
    io.save_npz_json(folder / network, arrays, meta)
    np.savez_compressed(folder / f"weights_{network}.npz", **weights)
    return folder / f"{network}.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--smoke", action="store_true", help="2 s per run, 64 test images: checks the pipeline")
    parser.add_argument("--workers", type=int, default=None, help="runs side by side (default: all of them, at most 7)")
    parser.add_argument("--threads", type=int, default=0, help="torch threads per run (default: cores / workers)")
    parser.add_argument("--match", choices=("area", "peak"), default="area",
                        help="area: λ x 20/τ (same window area, default); peak: λ unchanged")
    parser.add_argument("--rerun", action="store_true", help="simulate again")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    mode = "smoke" if args.smoke else "full"
    jobs = jobs_default()
    started = time.perf_counter()
    print("smoke test (rate vs gamma window): Gütig λ×1 at w*; 0-50 s from the trained weights", flush=True)
    for n, v in jobs:
        p = params_for(n, v, args.match)
        g = p["gutig"]
        print(f"  {io.LABELS[n]:5s} {v:12s} τ {g['tau_ms']:4g} ms, λ {g['lam']:.3e}, step at Δt->0 "
              f"{100 * g['alpha'] * g['lam'] * g['w_max_us'] * (p['w_target_us'] / g['w_max_us']) ** g['mu'] / p['w_target_us']:.1f} % "
              f"of w*" + (", ADS x100" if p["homeostasis"] == "cell" else ""), flush=True)
    failed = []
    if not args.summary_only:
        workers = args.workers or min(len(jobs), 7)
        threads = args.threads or max(1, (os.cpu_count() or 1) // workers)
        print(f"{len(jobs)} runs, {workers} side by side, {threads} threads each", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_job, (mode, n, v, threads, args.match, args.rerun)): (n, v) for n, v in jobs}
            for f in as_completed(futures):
                n, v = futures[f]
                try:
                    r = f.result()
                except Exception as err:  # one failed run must not lose the others
                    failed.append((n, v))
                    print(f"  FAILED {n} {v}: {err!r}", flush=True)
                else:
                    what = "loaded" if r["loaded"] else f"simulated in {r['minutes']:.1f} min ({r['ms_per_step']:.2f} ms/step)"
                    print(f"  {n} {v:12s} {what}; accuracy tests {r['accuracy_minutes']:.1f} min", flush=True)
    for n in NETS:
        variants = [v for m, v in jobs if m == n]
        try:
            path = summarise(mode, n, variants, args.match)
            print(f"saved {path}", flush=True)
        except Exception as err:
            failed.append((n, "summary"))
            print(f"  summary of {n} FAILED: {err!r}", flush=True)
    print(f"done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)
    if failed:
        sys.exit(f"{len(failed)} failed: {failed}")


# ---------------------------------------------------------------------------
# Loading and figures (NumPy and Matplotlib only; smoke_test_rate.ipynb)
# ---------------------------------------------------------------------------

REF = "gutig__w_star"  # part 5's τ = 20 ms run
SERIES = ("gutig_tau5", "gutig_tau10", "gutig_tau20", "gutig_tau40", "gutig_ads")
SHADES = {"gutig_tau5": 0.72, "gutig_tau10": 0.45, "gutig_tau20": 0.0, "gutig_tau40": -0.45}  # light -> dark gold


def _style(v):
    import style as S
    from matplotlib.colors import to_hex, to_rgb

    if v == "frozen":
        return dict(color=S.COLORS["frozen"], lw=1.4, ls="-")
    if v == "gutig_ads":
        return dict(color=S.COLORS["vr_ads"], lw=2.2, ls="-.")  # teal: ADS
    rgb = np.array(to_rgb(S.COLORS["gutig"]))
    a = SHADES[v]
    rgb = rgb + (1 - rgb) * a if a >= 0 else rgb * (1 + a)  # tint (shorter τ) or shade (longer τ)
    return dict(color=to_hex(rgb), lw=2.4 if v == "gutig_tau20" else 1.9, ls="-")


def label(v):
    return {"frozen": "frozen", "gutig_ads": "Gütig + ADS ×100 (τ 20 ms)",
            "gutig_tau20": "Gütig, τ 20 ms (part 5)"}.get(v, f"Gütig, τ {v.replace('gutig_tau', '')} ms")


def load(smoke=False):
    """{network: {variant: {key: array}}}: the new runs, part 5's τ = 20 ms run and the frozen network (0-50 s)."""
    D = {}
    for n in NETS:
        D[n] = {}
        path = (OUT / ("smoke" if smoke else "") / n).with_suffix(".npz")
        if path.is_file():
            arrays, meta = io.load_npz_json(path)
            for v in meta["variants"]:
                D[n][v] = {k[len(v) + 2:]: x for k, x in arrays.items() if k.startswith(v + "__")}
            D[n]["_meta"] = meta
            with np.load(path.with_name(f"weights_{n}.npz")) as d:
                for v in meta["variants"]:
                    D[n][v]["w_end"] = d[f"{v}__w_end"].astype(np.float64)
        arrays5, _ = io.load_npz_json(io.DATA / "runs" / n)
        for v, src in (("gutig_tau20", REF), ("frozen", "frozen")):
            q = {k[len(src) + 2:]: x for k, x in arrays5.items() if k.startswith(src + "__")}
            out = {}
            for k, x in q.items():
                if k.startswith("block_") or k.startswith("rate_"):
                    out[k] = x[:50] if k.startswith("block_") else x[:250]
            out["cell_rate_error"] = q["cell_rate_error"][:10]
            if v != "frozen":
                keep = q["acc_t_s"] <= 50 + 1e-9
                out.update(acc_t_s=q["acc_t_s"][keep], acc=q["acc"][keep])
                keep = q["snap_t_s"] <= 50 + 1e-9
                for k in ("snap_t_s", "w_mean", "w_rel_abs_change", "pull_b", "w_hist_log"):
                    out[k] = q[k][keep]
                with np.load(io.DATA / "runs" / "weights" / f"{n}__{REF}.npz") as d:
                    out["w_end"] = d["w_50s"].astype(np.float64)
            else:
                out["acc_t_s"], out["acc"] = np.array([0.0, 50.0]), np.repeat(arrays5[f"{REF}__acc"][0], 2)
            D[n][v] = out
        D[n]["_edges"] = arrays5["weight_edges_log"]
        with np.load(io.DATA / "runs" / "weights" / f"{n}__{REF}.npz") as d:
            D[n]["_trained"] = d["w_0s"].astype(np.float64)
    return D


def present(D, n):
    return [v for v in ("frozen", *SERIES) if v in D[n]]


def windows_figure():
    """Figure S0: the STDP windows against the gamma cycle (area matched), and the per-pair step."""
    import matplotlib.pyplot as plt

    import style as S

    S.apply_theme()
    dt = np.linspace(-60, 60, 1201)
    fig, ax = plt.subplots(figsize=(11, 4.2), constrained_layout=True)
    for x in (-GAMMA_PERIOD_MS, 0, GAMMA_PERIOD_MS):
        ax.axvline(x, color="#9c9c9c", lw=1, ls=":" if x else "-")
    ax.axvspan(-GAMMA_PERIOD_MS, GAMMA_PERIOD_MS, color="#eeeeee", lw=0, zorder=0)
    for v in ("gutig_tau5", "gutig_tau10", "gutig_tau20", "gutig_tau40"):
        tau = float(v.replace("gutig_tau", ""))
        k = (TAU_REF / tau) * np.exp(-np.abs(dt) / tau) * np.sign(dt)
        ax.plot(dt, k, **_style(v), label=f"{label(v)}: peak ×{TAU_REF / tau:g}, K(14 ms) = {np.exp(-GAMMA_PERIOD_MS / tau):.2f}")
    ax.text(GAMMA_PERIOD_MS, 3.6, " one gamma cycle later", fontsize=8, color="#6b6b6b")
    ax.text(-GAMMA_PERIOD_MS, 3.6, "one cycle earlier ", fontsize=8, color="#6b6b6b", ha="right")
    ax.set(xlabel="Δt = t_post − t_pre (ms)", ylabel="change per pair (× part 5's peak)", xlim=(-60, 60), ylim=(-4.3, 4.3))
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"Figure S0 — the STDP windows tested (same area), against PING's gamma cycle ({GAMMA_PERIOD_MS:.1f} ms)",
                 loc="left", fontweight="bold")
    io.save_figure(fig, "s0_windows", folder="smoke_test_rate")
    plt.show()


def _five(y):
    y = np.asarray(y, float)
    n = len(y) // 5
    return (np.arange(n) + 0.5) * 5, np.nanmedian(y[: n * 5].reshape(n, 5), axis=1)


def time_figure(D):
    """Figure S1: over 50 s, per network: accuracy, E rate, per-cell rate error, mean weight, distance, pull b."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    import style as S

    S.apply_theme()
    rows = ("acc", "block_E_rate_hz", "cell_rate_error", "w_mean", "w_rel_abs_change", "pull_b")
    ylab = ("test accuracy (%)", "E rate (Hz, 5-s median)", "per-cell rate error\n(5-s windows)",
            "mean weight (× trained)", "distance from trained\n(% of trained mean)", "pull b")
    fig, ax = plt.subplots(len(rows), 2, figsize=(13, 2.5 * len(rows) + 1), sharex=True, constrained_layout=True)
    for c, n in enumerate(NETS):
        for v in present(D, n):
            q, st = D[n][v], _style(v)
            if "acc" in q:
                ax[0, c].plot(q["acc_t_s"], q["acc"], marker="o", ms=3, **st)
            if "block_E_rate_hz" in q:
                ax[1, c].plot(*_five(q["block_E_rate_hz"]), **st)
            if "cell_rate_error" in q:
                e = q["cell_rate_error"]
                ax[2, c].plot((np.arange(len(e)) + 0.5) * 5, e, marker="o", ms=3, **st)
            if v == "frozen":
                for r in (3, 4, 5):
                    ax[r, c].axhline({3: 1, 4: 0, 5: 0}[r], **st)
                continue
            t = q["snap_t_s"]
            ax[3, c].plot(t, q["w_mean"] / q["w_mean"][0], **st)
            ax[4, c].plot(t, 100 * q["w_rel_abs_change"], **st)
            ax[5, c].plot(t, q["pull_b"], **st)
        ax[0, c].set_title(io.LABELS[n], fontweight="bold", fontsize=11)
        ax[-1, c].set_xlabel("plasticity time (s)")
    for r, l in enumerate(ylab):
        ax[r, 0].set_ylabel(l)
    vs = [v for v in ("frozen", *SERIES) if any(v in D[n] for n in NETS)]
    fig.legend(handles=[Line2D([], [], **_style(v), label=label(v)) for v in vs], loc="outside lower center",
               ncol=len(vs), fontsize=8.5, frameon=False)
    fig.suptitle("Figure S1 — Gütig λ×1 at w* with the STDP window shorter and longer than the gamma cycle, and with ADS "
                 "(COBA), 0-50 s", fontsize=12, fontweight="bold")
    io.save_figure(fig, "s1_over_time", folder="smoke_test_rate")
    plt.show()


_DIGIT_MEANS = {}


def _digit_means():
    if "X" not in _DIGIT_MEANS:
        pix, lab = P.mnist()
        _DIGIT_MEANS["X"] = np.stack([pix[lab == d].mean(axis=0) for d in range(10)]).astype(np.float64)
    return _DIGIT_MEANS["X"]


def cell_measures(D, n, v):
    """Tuning kept, per-cell scale and change beyond it, over the E cells that fire (as plot_findings Figure 9)."""
    X = _digit_means()
    w0, w1 = D[n]["_trained"], D[n][v]["w_end"]
    cells = np.flatnonzero(P.active_cells(n))
    d0, d1 = X @ w0[:, cells], X @ w1[:, cells]
    d0, d1 = d0 - d0.mean(0), d1 - d1.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        tuning = (d0 * d1).sum(0) / np.sqrt((d0 ** 2).sum(0) * (d1 ** 2).sum(0))
    m = (w0 > 0) & (P.mean_pixel_rates() > 0)[:, None]
    scale, shape = [], []
    for j in cells:
        k = m[:, j]
        if k.sum() >= 10:
            s = w1[k, j].mean() / w0[k, j].mean()
            scale.append(s)
            shape.append(np.abs(w1[k, j] / s - w0[k, j]).mean() / w0[k, j].mean())
    return dict(tuning=float(np.nanmedian(tuning)), scale=float(np.median(scale)), shape=float(np.median(shape)))


def end_figure(D):
    """Figure S2: at 50 s, against τ_STDP: accuracy, rate error, tuning kept, per-cell scale (ADS run: a separate mark)."""
    import matplotlib.pyplot as plt

    import style as S

    S.apply_theme()
    keys = ("acc", "rate_error", "tuning", "scale")
    ylab = ("test accuracy at 50 s (%)", "per-cell rate error, 45-50 s", "tuning kept (median)", "per-cell scale (median)")
    fig, ax = plt.subplots(1, len(keys), figsize=(17, 4.2), constrained_layout=True)
    rows = []
    for n, marker in zip(NETS, ("o", "s")):
        taus, vals = [], {k: [] for k in keys}
        for v in ("gutig_tau5", "gutig_tau10", "gutig_tau20", "gutig_tau40", "gutig_ads"):
            if v not in D[n]:
                continue
            q = D[n][v]
            cm = cell_measures(D, n, v)
            row = dict(acc=float(q["acc"][-1]), rate_error=float(q["cell_rate_error"][-1]), **cm)
            rows.append((n, v, row))
            if v == "gutig_ads":
                for a, k in zip(ax, keys):
                    a.plot([TAU_REF], [row[k]], marker="*", ms=15, ls="none", color=_style(v)["color"],
                           label=f"{io.LABELS[n]}: Gütig + ADS (τ 20 ms)")
                continue
            taus.append(float(v.replace("gutig_tau", "")))
            for k in keys:
                vals[k].append(row[k])
        for a, k in zip(ax, keys):
            a.plot(taus, vals[k], marker=marker, ms=7, lw=1.6, color=S.NET_COLORS[n], label=f"{io.LABELS[n]}: Gütig, by τ")
            if k == "acc":
                a.axhline(float(D[n]["frozen"]["acc"][0]), color=S.NET_COLORS[n], lw=1, ls="--")
            if k == "rate_error":
                a.axhline(float(D[n]["frozen"]["cell_rate_error"][-1]), color=S.NET_COLORS[n], lw=1, ls="--")
    for a, l in zip(ax, ylab):
        a.axvline(GAMMA_PERIOD_MS, color="#9c9c9c", lw=1, ls=":")
        a.set(xscale="log", xlabel="τ_STDP (ms, log; dotted: one gamma cycle)", ylabel=l)
        a.set_xticks([5, 10, 20, 40], ["5", "10", "20", "40"])
        a.minorticks_off()
    ax[0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Figure S2 — at 50 s, against the STDP time constant (dashed: frozen network; star: Gütig + ADS ×100)",
                 fontsize=12, fontweight="bold")
    io.save_figure(fig, "s2_at_50s", folder="smoke_test_rate")
    plt.show()
    print(f"{'at 50 s':34s}{'acc %':>8s}{'rate err':>10s}{'tuning':>8s}{'scale':>8s}{'shape %':>9s}")
    for n in NETS:
        f = D[n]["frozen"]
        print(f"{io.LABELS[n] + ' frozen':34s}{f['acc'][0]:8.1f}{f['cell_rate_error'][-1]:10.2f}")
        for m, v, row in rows:
            if m == n:
                print(f"{io.LABELS[n] + ' ' + label(v):34s}{row['acc']:8.1f}{row['rate_error']:10.2f}{row['tuning']:8.3f}"
                      f"{row['scale']:8.2f}{100 * row['shape']:9.1f}")


if __name__ == "__main__":
    main()
