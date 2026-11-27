# Plasticity rules: checking snnlab against the papers, then using the rules on trained networks

This folder answers two questions, in order:

1. **Are snnlab's plasticity rules the published rules?** Van Rossum, Bi & Turrigiano (2000)
   STDP with synaptic scaling and integral control; Gütig et al. (2003) weight-dependent STDP;
   Graupner & Brunel (2012) calcium-based plasticity.
2. **What do these rules do to PING's cells and to the trained PING and COBA networks, and which
   rule keeps the networks working?**

Everything uses snnlab's public API. Section 3 also reads the trained exp022 networks straight from
`.pingstore/runs/exp022-r039-compute` (no Pingstore code). Generated data goes to `data/` (ignored by
Git), one folder per notebook, as the scratch rule in `notes/rules/experiment.md` asks. Every figure is
also copied to `<section>/results/<notebook>/`, next to the notebooks and kept by Git, so figures
survive when a notebook's outputs are lost (`snn_tools.theme()` does this). Checked
against snnlab 0.34.0 (commit `3f5a267e`).

## Layout

```
plasticity rules/
├── common/                     shared code, no notebooks
├── 1_rule_checks/              is each rule the published rule?
│   └── results/                every figure of these notebooks, one folder per notebook
├── 2_parameter_effects/        what the parameters do in one PING cell and a small network
│   └── results/
├── 3_trained_networks/         the rules on the trained exp022 PING and COBA networks
│   └── results/
└── data/                       generated, one folder per notebook (not in Git)
```

Notebooks are numbered by section: notebook 1.3 is `1_rule_checks/03_synaptic_scaling.ipynb`.

## How to run

The project environment has no Jupyter kernel. From the repository root:

```
uv pip install ipykernel
```

Then open a notebook in VS Code and select the kernel `.venv (Python 3.10)`. `uv sync` removes
ipykernel again; repeat the command when that happens. Or, without installing anything:

```
uv run --with jupyterlab jupyter lab "plasticity rules"
```

Every notebook prints its timings, and the long ones print a projected total after the first chunk.
Section 3's long runs can also run from a terminal (the command is in notebooks 3.2 and 3.3).

## Section 1 — rule checks

| Notebook | Content | Runtime (estimate) |
|---|---|---|
| 1.1 `01_stdp_windows` | Single pairs, weight factors, random trains against float64 references and Brian2, dt halving | minutes |
| 1.2 `02_poisson_fixed_points` | Imposed Poisson trains: fixed points, learning speed, distributions; the corrected van Rossum rule | minutes (`fast`) |
| 1.3 `03_synaptic_scaling` | Scaling: float32 precision, the float32-safe fix, closed loop, controller stability | about 15 min |
| 1.4 `04_vanrossum_fig3_neuron` | Van Rossum Fig. 3A in the paper's neuron: built-in against full rule | 10–30 min |
| 1.5 `05_vanrossum_fig5_competition` | Van Rossum Fig. 5: competition only with scaling; P against PI | 30–60 min |
| 1.6 `06_gutig_fig4_bimodality` | Gütig Fig. 4: the $\mu$ sweep from bimodal to unimodal; `paper` preset with Gütig's $\lambda$ = 0.001 to test whether the speed-up hid the bimodality | 20–40 min (`quick`), 3–5 h (`paper`) |
| 1.7 `07_brian2_twin` | An independent Brian2 implementation of the full van Rossum model | about 20 min |
| 1.8 `08_calcium_graupner_brunel` | Graupner & Brunel: Fig. 2C against a float64 reference and Brian2's own example (with and without noise); all six Fig. 2 panels with their Table S1 sets; Fig. 4A and 4C,D with the cortical-slices fit (Table S2); that fit at the networks' rates | about 30–40 min |
| 1.9 `09_fast_network_rule` | The rules of section 3 equal the validated ones (fast STDP, homeostasis, existing synapses only, noise, two-state calcium); cost per step on the real projection | about 5 min |

## Section 2 — parameter effects

| Notebook | Content | Runtime (estimate) |
|---|---|---|
| 2.1 `01_rules_on_a_ping_cell` | Both STDP rules on PING's E cell, asynchronous vs gamma inhibition at matched rate; 13 parameter variations | 30–60 min |
| 2.2 `02_small_ping_and_coba_networks` | Small untrained PING and rate-matched COBA networks with Poisson input: frozen, van Rossum, van Rossum + scaling | 30–60 min |

## Section 3 — trained networks

exp022's rate-matched pair TR02 (PING and COBA, 25 Hz ceiling, seed 42); plastic sensory weights X→E.

| Notebook | Content | Runtime (estimate) |
|---|---|---|
| 3.1 `01_weight_distributions` | Histograms and maps of every trained matrix; the rules' parameters derived from the weights ($w^*$, zeros, bounds, speed, calcium mean field) | about 1 min, no simulation |
| 3.2 `02_one_digit` | One digit for 10 s: 9 conditions × 2 networks; activity, overlaid rasters, ISIs, rhythm, spectra, weights, homeostasis, accuracy; scorecard | 6–7 h sequential, about 2–3 h with `run_parallel.py` (`smoke`: 15 min) |
| 3.3 `03_ten_digits` | The same with 50 different images, five of each digit | as 3.2 |
| `run_parallel.py` | Runs the conditions of 3.2 or 3.3 in parallel processes and saves them where the notebook loads them | — |
| 3.4 `04_conclusions` | Both scorecards side by side; accuracy against activity; one factor at a time; the verdict | seconds |

The conditions of 3.2 and 3.3 run each rule as its paper defines it, and vary homeostasis on van
Rossum's rule only (decided 26 Nov):

| Condition | Rule | Homeostasis |
|---|---|---|
| `frozen` | none | — |
| `vr` | van Rossum as the paper: restricted pairing, noise $\sigma$ | none |
| `vr_cell` | van Rossum | per neuron (each cell's own frozen rate) |
| `vr_network` | van Rossum | network (population mean rate) |
| `additive_network` | van Rossum's potentiation with constant depression: no fixed point $w^*$ | network (population mean rate) |
| `vr_no_noise` | van Rossum without the noise (control) | none |
| `vr_paper_speed` | van Rossum at the paper's speed (STDP and scaling ×1) | none |
| `gutig` | Gütig as the paper: all-to-all, $\alpha$ = 1.05, $\mu$ set by $w^*$ (≈ 0.025) | none |
| `calcium` | Graupner–Brunel, cortical-slices fit (SI Table S2), the paper's per-synapse strength; reported apart | none |

`additive_network` and `vr_paper_speed` were added on 27 Nov, after sections 1 and 2 showed van
Rossum's rule erasing the starting weights. They ask where the forgetting comes from: the rule's
single fixed point (`additive_network` has none, and only the network goal holds the activity) or
the 10× speed-up (`vr_paper_speed`). See 3.1 D7.

Parameters, set from the trained weights in 3.1:

- **$w^*$** = the rate-weighted mean of the existing weights, so each cell keeps its drive. The papers'
  absolute values do not transfer (van Rossum's $w^*$ = 333 pS is about 100× below these weights);
  only $c_d$ = 0.003, $\sigma$ = 0.015 and $\tau$ = 20 ms do.
- **Only existing synapses learn**; zero weights stay zero, in every rule.
- **Gütig**: $\mu = \ln\alpha / \ln((1-\hat w^*)/\hat w^*)$ puts his fixed point at $w^*$ with his
  $\alpha$; $\lambda$ makes the change per pair at $w^*$ equal van Rossum's.
- **Speed**: STDP 10× and scaling 100× faster than the papers; calcium at the paper's speed. At the
  papers' speeds, 10 s moves a bright synapse about 15 % of the way and scaling (sensor 100 s) does
  nothing. The factors are our choice, not a convention: experimentally, synaptic scaling takes hours
  to days and Hebbian plasticity seconds to minutes, and network models routinely use much faster
  homeostasis (Zenke, Hennequin & Gerstner 2013; Zenke & Gerstner 2017). STDP stays the faster
  process, as in the papers.
- **Calcium**: the paper's cortical-slices fit (fitted to Sjöström et al. 2001 and characterised for
  rates and Poisson firing), its delay on the calcium only, and the paper's synaptic strength
  $w = w_0 + \rho(w_1 - w_0)$ per synapse: each trained weight is its synapse's mean at $\rho$ = 0.5 and
  can move between 0.31× and 1.69× (`common/calcium_rule.py`). It is still not a like-for-like
  comparison (no fixed point at $w^*$, no noise in snnlab, no speed matching), so it is reported apart.

**Order:** 1.8 and 1.9 first (1.9 must pass), then 3.1, then 3.2 with `PRESET = "smoke"`, then 3.2
and 3.3 with `"full"`, then 3.4. For the full runs, run the conditions in parallel first, then the
notebook (it loads every saved result):

```
caffeinate -i uv run python "plasticity rules/3_trained_networks/run_parallel.py" --stream one_digit
caffeinate -i uv run python "plasticity rules/3_trained_networks/run_parallel.py" --stream ten_digits
```

To add conditions to a stream that has already run, name them; every saved result is loaded:

```
caffeinate -i uv run python "plasticity rules/3_trained_networks/run_parallel.py" --stream one_digit --conditions additive_network vr_paper_speed
```

## Files in `common/`

| File | Purpose |
|---|---|
| `plasticity_reference.py` | Float64 NumPy references for every rule (pair STDP, restricted pairing, scaling, calcium) and the theory (drift, diffusion, Fokker–Planck, Gütig Eq. 15/19, van Rossum Eqs. 11–14, Graupner–Brunel mean field). Imports nothing from snnlab. |
| `vanrossum_rule.py` | The full van Rossum model as a `CustomPlasticity` (noise, restricted pairing, float32-safe PI scaling); validated in 1.2–1.7. |
| `network_rules.py` | The same rules computed only where spikes occur, for 784 × 1024 projections: van Rossum or Gütig, restricted or all-to-all, noise, existing synapses only, per-cell or network homeostasis. Checked in 1.9. |
| `calcium_rule.py` | Graupner & Brunel with snnlab's equations, the paper's per-synapse strength ($w_0$ to $b\,w_0$) and the delay on the calcium only. Checked against snnlab's `CalciumPlasticity` in 1.9. |
| `trained_networks.py` | Loads and checks the exp022 cells, authors the networks, the MNIST streams, the conditions, the rule parameters, the per-presentation runs with caching, and accuracy. Copied from exp002/exp007. |
| `measures.py` | Rates, ISIs, rhythmicity contrast, rhythm frequency, spectra and gamma cycles per block (copied from exp007's analysis); the scorecard row. |
| `figures.py` | Section 3's figures and colours (colour = homeostasis, line style = rule). |
| `snn_tools.py` | Chunked plastic simulations, checkpoints, spike replay, the papers' neurons, data and results folders (figures mirrored into `results/`), theme, timing. |
| `ping_tools.py` | The small PING / COBA network of 2.2. |

## Results so far (first runs of 1.1, 1.2, 1.4, 1.8 and 1.9, 26 Nov 2026)

- **The built-in STDP rules compute their formulas.** One pair per synapse gives the exact window for
  all five exponent pairs (residual ~$5\times10^{-6}\,a_+$), and $\Delta w = 0$ at $\Delta t = 0$. Over
  3 s of random trains snnlab stays within $10^{-3}\,a_+$ of the float64 reference; against NEST's
  update order it differs only at coincident steps, by ~$10^{-2}\,a_+$. The dt dependence is first
  order (1.1).
- **Gütig's fixed points and speeds are right** for every $\mu$ (1.2 B).
- **Pairing changes speed, not equilibrium.** At 40 Hz all-to-all relaxes at 0.95 /s, restricted
  pairing at 0.37 /s, both as predicted, to the same $w^*$ (1.2 C).
- **The built-in van Rossum rule has the right mean and the wrong shape.** In the paper's neuron
  (1.4, 150 s): built-in CV 0.04, skew 0.31; restricted without noise CV 0.03; the full rule CV 0.24,
  skew 1.15, matching Eq. 14.
- **A limit of my theory, not of snnlab:** for noise-free rules the Fokker–Planck curves are too wide
  (correlated jumps treated as independent; note in 1.2).
- **snnlab's calcium rule computes Graupner & Brunel's equations** (1.8 A–B, DP set): after 60 pairs,
  snnlab, the float64 reference and Brian2 without noise give the same $\rho$ at every $\Delta t$.
  Without the paper's noise, Fig. 2C becomes a staircase (0.33 or 1.67); Brian2 with noise reproduces
  the paper's smooth curve (1.8 C).
- **The fast rules equal the validated ones** (1.9): parts A, C and D passed; part B printed CHECK
  because of a faulty test metric (now fixed), while its figure shows the per-cell factors on the
  reference and the network factor within 0.004 %.
- **A plastic step costs 11–13 ms** on the 784 × 1024 projection whichever rule runs (1.9 E):
  snnlab's per-step bookkeeping dominates. Hence `run_parallel.py`.

**Sections 1 and 2, all runs (27 Nov 2026).** 1.1–1.5 and 1.7 confirm the rules; 1.6 reproduces the
unimodal side of Gütig's Fig. 4 but not the bimodal additive case at $\lambda$ = 0.02 (the `paper`
preset tests the speed-up). In 2.1 and 2.2, van Rossum's rule pulls every active weight to $w^*$:
after 20–40 s the weights are uncorrelated with their starting values ($|r| \le 0.08$), with or
without noise. $w^*$ sets the rate (×2 drives the cell to 70–100 Hz); Gütig's fixed point must sit at
the starting weights or the rate explodes; PING's rhythmicity contrast saturates at 1, so PING is
judged by spectra and cycles. 1.9 F (two-state calcium) printed CHECK; its numbers are pending.

## Audit: snnlab against the papers

Source files: `snnlab/plasticity.py` (specifications), `snnlab/sim/runtime/plasticity_rules.py`
(kernels) and `snnlab/sim/runtime/plasticity.py` (the session that applies them).

### Gütig weight-dependent STDP (`NonlinearSTDP`)

| Item | Paper / NEST | snnlab | Verdict |
|---|---|---|---|
| Weight factors | $f_+ = (1-\hat w)^{\mu}$, $f_- = \alpha \hat w^{\mu}$ | $((w_{\max}-w)/\mathrm{span})^{\mu_+}$, $((w-w_{\min})/\mathrm{span})^{\mu_-}$ | Correct (1.1) |
| Amplitudes | $\lambda$, $\alpha\lambda$ on normalised weights | absolute `a_plus`, `a_minus` | Correct with $a_+ = \lambda\,\mathrm{span}$, $a_- = \alpha\lambda\,\mathrm{span}$ |
| Pairing | all-to-all | all-to-all traces | Correct |
| $\Delta t = 0$ | depression side (Gütig) | same-step pairs never pair (NEST) | Deliberate convention |
| Order within a step | NEST: potentiation, then depression with the updated weight | both from the start-of-step weight | Second-order difference at coincident steps (1.1 C–D) |

### Van Rossum STDP, as built in exp001–exp007

| Item | Paper | snnlab | Verdict |
|---|---|---|---|
| Deterministic part | $+c_p e^{-\delta t/\tau}$; $-c_d w\, e^{\delta t/\tau}$ | `NonlinearSTDP(mu_plus=0, mu_minus=1)` | Exact |
| Noise $\nu w$, $\sigma = 0.015$ | in every update | absent | **Missing**: distribution several times too narrow (1.4) |
| Pairing | restricted nearest-spike (NEST `stdp_nn_restr_synapse`) | all-to-all only | **Differs**: same fixed point, faster learning (1.2 C) |
| Upper bound | none | required | exp001–exp007 set it at the largest trained weight; section 3 uses 4× that |

`vanrossum_rule.py` and `network_rules.py` add the noise and the restricted pairing.

### Synaptic scaling with integral control (`SynapticScaling`)

| Item | Paper (Eq. 3) | snnlab | Verdict |
|---|---|---|---|
| Sensor, update, units, defaults | as in the paper | Euler step per time step | Correct |
| Scope | all excitatory synapses of the neuron | per projection | Differs when a neuron has several excitatory projections |
| Precision | — | float32 weights | **Broken at the paper's gains** (increment below float32 resolution; 1.3 A). `vanrossum_rule.py` and `network_rules.py` use a float32-safe deferred application |

### Calcium (`CalciumPlasticity`)

| Item | Paper | snnlab | Verdict |
|---|---|---|---|
| Equations, DP parameter set | Graupner & Brunel Eq. 1, Table S1 | same, as defaults | **Correct** (1.8 A–B, run 26 Nov: snnlab = float64 reference = Brian2 without noise) |
| Noise $\sigma = 2.83$ | yes | absent | **Missing**: transitions become all-or-none, Fig. 2C becomes a staircase (1.8 C, run 26 Nov) |
| Delay $D$ | presynaptic calcium delay | the projection's transmission delay | Equivalent for imposed spikes; in a network it also delays the EPSP. `calcium_rule.py` delays only the calcium |
| Synaptic strength | $w = w_0 + \rho(w_1 - w_0)$, $w_1 = b\,w_0$ | $w = w_{\min} + \rho\,(w_{\max} - w_{\min})$, one scale per projection | `calcium_rule.py` uses the paper's, per synapse |
| Other parameter sets | Table S1 (Fig. 2), Table S2 (fits) | any, as parameters | All six Fig. 2 panels and the cortical fit's Fig. 4 behaviours are checked in 1.8 D–E |

### Other findings

- **`COBA_LIF` ignores its potentials** ($E_L$, $E_{\rm exc}$, $E_{\rm inh}$, $V_{\rm reset}$ are module
  constants). `snn_tools.coba_lif` uses `COBA_ALIF` with zero adaptation for the papers' neurons.
- **Timescale order in exp001–exp007.** They sped up scaling 100× but not STDP, so scaling became the
  faster process. Sections 1–3 speed up both (STDP 10×, scaling 100×).
- **Same-step convention in a neuron.** A spike an input triggers in the same step does not
  potentiate (1.4 counts these pairs).

## Plan

| # | Experiment | Where | Status |
|---|---|---|---|
| E1–E4 | Windows, Poisson fixed points, scaling, van Rossum Fig. 3A | 1.1–1.4 | run (1.3 rerun pending) |
| E5–E7 | Van Rossum Fig. 5, Gütig Fig. 4, Brian2 twin | 1.5–1.7 | written |
| E8 | Calcium: Fig. 2C (DP), all six Fig. 2 panels, Fig. 4A/4C,D (cortical fit), network rates | 1.8 | A–C run; D–F written |
| E9 | Fast network rule = validated rules; two-state calcium rule | 1.9 | A–E run; F written |
| E10–E11 | Parameter effects on a PING cell; small untrained networks | 2.1–2.2 | written |
| E12 | Trained weights and the rules' parameters | 3.1 | written |
| E13 | Trained networks, one digit and ten digits; conclusions | 3.2–3.4 | written |
| Next (part two) | Other neuron types; iSTDP on I→E and plastic E→I; training with the rule itself | — | — |

## Status

Results seen so far: 1.1, 1.2, 1.4, 1.8 (A–C) and 1.9 (A–E). Everything else is checked statically
(compile, ruff, valid notebooks); the analysis and figure code of section 3 also ran on synthetic
spike trains. The new parts (1.8 D–F, 1.9 F, section 3) have not run yet. Expect small fixes on
first runs; send the error and the cell.
