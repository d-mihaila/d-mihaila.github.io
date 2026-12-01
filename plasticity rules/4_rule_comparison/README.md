# 4 — Rule comparison: the papers, their parameters, PING and COBA

One place to compare the three rules, with few tests and one look. Every figure has three
columns (van Rossum | Gütig | calcium). Colour is the rule variant, line style the network:

| Variant | Colour | Section-3 condition |
|---|---|---|
| frozen (no plasticity) | near-black | `frozen` |
| van Rossum: STDP only | dark blue | `vr` |
| van Rossum: STDP + ADS (activity-dependent scaling) | aqua | `vr_cell` |
| Gütig | amber | `gutig` |
| calcium (Graupner & Brunel) | red | `calcium` |
| PING / COBA | solid / dotted lines | |

The scripts compute; the notebook only plots. Results go to `plasticity rules/data/4_rule_comparison/`
(ignored by Git); the notebook saves every figure to `4_rule_comparison/results/`.

## How to run

From the repository root (`d-mihaila.github.io`), in this order:

```
uv run python "plasticity rules/4_rule_comparison/run_1_papers.py"
caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_2_parameters.py"
caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_3_networks.py"
uv run --with jupyterlab jupyter lab "plasticity rules/4_rule_comparison/rule_comparison.ipynb"
```

| Script | Needs | Runtime (estimate) | Check first with |
|---|---|---|---|
| `run_1_papers.py` | NumPy, SciPy | 20–40 min (`--preset paper`) | `--preset smoke` (seconds) or `--preset quick` (~3 min) |
| `run_2_parameters.py` | snnlab, the exp022 bank | 15–30 min, 4 workers | `--smoke` (~1–2 min) |
| `run_3_networks.py` | snnlab, the exp022 bank, MNIST | minutes when section 3's runs are saved; 2–3 h per stream if not | — |

The three scripts are independent; run them in any order or side by side. Useful options:
`run_1_papers.py --parts vr_fig5 gutig_fig2bc`, `run_2_parameters.py --seconds 20`,
`run_3_networks.py --stream both` (adds the one-digit stream), `--rerun` (simulate again).
If numba is installed, `run_1_papers.py` uses it for one loop (same numbers, faster).

## What each part shows

**Part 1 — the papers' own figures, with the papers' parameters** (`paper_models.py`, float64 NumPy,
the papers' neurons and protocols):

- van Rossum et al. 2000: Fig. 2a (Bi & Poo's data, digitized into `paper_data/`, and the rule's fit),
  Fig. 2c (60 pairings with multiplicative noise), Fig. 5a, b, c (two sets of 50 inputs, 15,000 s;
  STDP only vs STDP + ADS).
- Gütig et al. 2003: Fig. 1A (update functions), Fig. 2A (linear Poisson neuron: theory and
  simulation), Fig. 2B, 2C (integrate-and-fire neuron, N = 1000).
- Graupner & Brunel 2012: Fig. 2B (time above the thresholds, ρ̄), with Fig. 2A's traces and
  Fig. 2C's DP curve.
- Extras: the cortical-slices calcium set under Poisson firing (the set the networks use), and
  "rule maps": the expected change of one synapse in 10 s against pre and post rate, at the trained
  networks' parameters (mean field, no simulation).

**Part 2 — one or two parameters per rule** in a feed-forward "dummy" network: 200 Poisson inputs
(10 Hz) → 100 PING-like E cells, fixed Poisson inhibition scaled so the frozen network fires at
18 Hz. X→E starts from a normal matrix with PING's mean (its fixed point w*) and the SD of PING's
trained weights. Every rule runs with PING's own parameters and code (as in part 3); every condition
sees the same input spikes.

| Rule | Main parameter (Figure 4) | Second parameter (Figure 5) |
|---|---|---|
| van Rossum (STDP, STDP + ADS) | STDP window τ = 10, 20, 40 ms | noise σ = 0, PING's, 2 × PING's |
| Gütig | μ = 0.005, PING's, 0.2, 1 (α re-set so the fixed point stays at w*) | α = 1.02, 1.05, 1.10 (moves w*) |
| calcium | C_post × 0.6, 0.8, 1, 1.2 (the paper's dendritic-location effect) | C_pre × 0.5, 1, 1.5 |

Measures: E rate over time, final weight distribution, ISI distribution, correlation of the final
with the initial weights (how much of the starting pattern survives), weight CV.

**Part 3 — the trained PING and COBA networks for 10 s**, section 3's protocol: rasters (start vs
the last 250 ms), E and I rates over time, rhythmicity over time (contrast, rhythm frequency, E cells
per cycle), ISIs, spectra, X→E weight distributions at 0, 5 and 10 s (mean ± SD in the legend), test
accuracy at 0, 5 and 10 s (one figure per network, all four variants and the frozen network), and,
as an extra, accuracy change against weight change.

## Decisions, and the earlier results behind them

1. **Speed in the networks: STDP 10×, ADS 100× faster than the papers; calcium at its paper's
   speed** (section 3's settings, kept). At the papers' speeds 10 s does almost nothing: section 3's
   `vr_paper_speed` moved the weights by 2–4 % and changed accuracy by less than 1 pp on both
   streams, and ADS's 100-s sensor would barely respond. The speed-ups make the rules act within the
   10-s run; 10 s then equals about 100 s of the papers' STDP. Gütig's λ is set so that its change per
   pair at w* equals van Rossum's, so the two STDP rules run at the same speed. Calcium needs no
   speed-up: at network rates its effective time constant is seconds. **Flag:** with these factors
   ADS acts faster than STDP in the networks (PING's median STDP relaxation is 51 s at 10×; the
   scaling loop settles in seconds). Van Rossum had the opposite order (slow ADS, fast STDP). The
   ADS results are therefore "fast homeostasis", as most network models use, not his regime.
2. **Van Rossum keeps his noise** (σ = 0.015, × √10 with the speed-up). The noise is part of his
   fitted rule: Fig. 2c shows it reproduces the data's spread. Section 3 found no difference in
   activity or accuracy without it (ten digits: PING −0.8 vs +0.2 pp, COBA −34.0 vs −33.8 pp;
   one digit: PING −2.8 vs −4.0, COBA −10.6 vs −10.8 pp). Part 2's Figure 5 shows what it does:
   a wider weight distribution and faster decorrelation, at the same rate.
3. **ADS is per cell**, as in the paper (one activity sensor per neuron), with each cell's frozen rate
   as its goal, so the frozen network sits at the set point. Network-level homeostasis (`vr_network`)
   is not van Rossum's mechanism and is left out.
4. **Fixed points at the trained weights.** Van Rossum's w* = c_p/c_d and Gütig's fixed point (through
   μ, with his α = 1.05) are the rate-weighted mean of the trained weights, so each rule starts in
   balance. The papers' absolute values do not transfer (van Rossum's 333 pS is ~100× below these
   weights). Gütig's resulting μ (0.027 PING, 0.023 COBA) lies in the range his paper studies.
   Only existing synapses learn.
5. **Calcium**: the cortical-slices fit (fitted to rate- and timing-dependent data), the paper's
   per-synapse strength w0..b·w0 (each weight can move between 0.31× and 1.69× of its trained value),
   the presynaptic delay on the calcium only, no noise (snnlab has none).
6. **Stream: ten digits by default** (50 different images, 5 per digit). It is plasticity during normal
   operation, and its accuracy is the cleanest measure of forgetting. The one-digit stream (one image
   of a 2, 50 times) tests interference from a biased input: `--stream both`, and set
   `STREAM = "one_digit"` in the notebook.
7. **Part 1 runs the papers' own models in NumPy**, not snnlab: their neurons (van Rossum's and
   Gütig's integrate-and-fire cells, Gütig's linear Poisson neuron) and their durations (15,000 s;
   20,000 s and 10,000 s at λ = 0.001) are cheap in NumPy and would take hours in snnlab. Section 1 already showed
   that snnlab's rules equal the float64 references. The papers' conventions are kept: an input can
   trigger a spike in the same 0.1-ms step and then potentiates (van Rossum); Δt = 0 depresses (Gütig).
8. **Part 1 parameters read from the papers**: Fig. 2 uses c_p = 7 pS and a 70-mV driving force
   (the fit; c_p = 1 pS in the simulations); Fig. 5 uses correlation 0.2 (the figure's "Corr" axis)
   with van Rossum's own method (each input picks one of 1/c shared source trains every time step);
   Gütig's λ = 0.001 (0.003 for μ = 0 in Fig. 2A); calcium's DP set (SI Table S1) for Fig. 2.

## Limitations

- **Part 2 and part 3 were not run by me** (snnlab is not in my environment, and the runs are yours).
  They follow section 3's code exactly (`trained_networks.py`, `network_rules.py`, `calcium_rule.py`,
  `snn_tools.py`), passed static checks, and the notebook ran on stand-in data with the same keys.
  Expect small fixes on a first run; `--smoke` exists for that.
- **Part 1 was checked, not delivered**: quick runs in my sandbox reproduce the papers' values
  (e.g. Gütig's integrate-and-fire neuron at 40 Hz input: 245 Hz for μ = 1, 162 Hz for μ = 0.08, as
  his Fig. 2B), but the figures you see come from your run.
- **Digitized data** (Fig. 2a): about ±2 % on the y axis and ±3 % of the value on x; overlapping
  circles separated by eye.
- **Gütig's convergence**: small μ learns slowly; the notebook shows the rate traces. A finite λ biases
  small-μ rates upwards (a wider weight distribution with a log-like weight dependence has a higher
  mean): with `--preset quick` (λ × 10) the μ = 0.024 points sit clearly above the theory, at the
  paper's λ only slightly, as in his figure. The additive case (μ = 0) converges slowest.
- **Van Rossum Fig. 5** is a single run (no averaging), and the ADS sensor starts at its goal
  (snnlab's convention; the paper does not say).
- **Rule maps** are mean field for independent Poisson trains: no causal pre→post pairs, which in a
  neuron add potentiation for strong synapses (van Rossum's W_tot term).
- **Part 2's network** has homogeneous input rates (no MNIST structure), no rhythm, one weight seed and
  10 s; its inhibition is calibrated to one rate.
- **Part 3**: one trained network pair (TR02, seed 42), 10 s, 500 test images (binomial SD ≈ 1.4 pp;
  ~50 images per digit). snnlab does not pair spikes of the same step. The rhythmicity contrast
  saturates in PING; use the rhythm frequency and the cells per cycle there.

## What section 3 found (to compare with)

Accuracy change after 10 s, percentage points (section 3's summaries, 500 test images):

| Variant | PING, ten digits | COBA, ten digits | PING, one digit | COBA, one digit |
|---|---|---|---|---|
| van Rossum: STDP | −0.8 | −34.0 | −2.8 | −10.6 |
| van Rossum: STDP + ADS | −1.4 | −5.8 | −12.8 | −14.6 |
| Gütig | −0.4 | −5.8 | −0.2 | −4.6 |
| calcium | −2.0 | −1.0 | −18.4 | +0.8 |

## Files

| File | Purpose |
|---|---|
| `rule_comparison.ipynb` | all figures, with what to look for |
| `style.py` | colours, line styles, the three-column layout (no snnlab) |
| `paper_models.py` | the papers' models in NumPy (part 1) |
| `run_1_papers.py` | part 1 → `data/4_rule_comparison/1_papers/<preset>/` |
| `run_2_parameters.py` | part 2 → `data/4_rule_comparison/2_parameters/summary.npz` |
| `run_3_networks.py` | part 3 → `data/4_rule_comparison/3_networks/<stream>.npz` (cache: section 3's folder) |
| `paper_data/vanrossum2000_fig2a_bi_poo_1998.csv` | Bi & Poo (1998) as plotted in van Rossum Fig. 2a, digitized |
| `results/` | the notebook's figures (PNG) |
