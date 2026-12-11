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
caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_4_long.py"
caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_4b_slow_ads.py"   # after run_4_long.py
caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_4d_controls.py"   # after 4 and 4b; --smoke first; then run_final.py again
caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_4c_digit_correlations.py"   # after 4 (and 4b)
caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_5_random_init.py"   # independent of 3-4
uv run python "plasticity rules/4_rule_comparison/run_6_ping_sharpness.py"   # after 3; PING only, no simulation
uv run python "plasticity rules/4_rule_comparison/run_final.py"   # after 4 and 4b; no simulation
caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_7_steady_state.py" --smoke && \
caffeinate -i uv run python "plasticity rules/4_rule_comparison/run_7_steady_state.py"   # after 4 and 4b; PING, then COBA; ~15-18 h
uv run --with jupyterlab jupyter lab "plasticity rules/4_rule_comparison/rule_comparison.ipynb"
uv run python "plasticity rules/4_rule_comparison/run_final_steady.py"   # after part 7; no simulation, a few minutes
uv run --with jupyterlab jupyter lab "plasticity rules/4_rule_comparison/final_figures.ipynb"   # after run_final_steady.py
uv run --with jupyterlab jupyter lab "plasticity rules/4_rule_comparison/final_figures_50s.ipynb"   # the earlier 50-s set; after run_final.py
```

| Script | Needs | Runtime (estimate) | Check first with |
|---|---|---|---|
| `run_1_papers.py` | NumPy, SciPy | 20–40 min (`--preset paper`) | `--preset smoke` (seconds) or `--preset quick` (~3 min) |
| `run_2_parameters.py` | snnlab, the exp022 bank | 15–30 min, 4 workers | `--smoke` (~1–2 min) |
| `run_3_networks.py` | snnlab, the exp022 bank, MNIST | minutes when section 3's runs are saved; 2–3 h per stream if not | — |
| `run_4_long.py` | snnlab, the exp022 bank, MNIST | 3–5 h per stream, 4 workers (8 plastic runs of 500,000 steps) | `--smoke` (~5–10 min) |
| `run_4b_slow_ads.py` | as part 4; shares its cache | ~2 h (2 plastic runs side by side) | `--smoke` (~5 min) |
| `run_4d_controls.py` | as part 4; shares its cache | ~2-2.5 h, 4 runs with `--workers 4` (`--variants`, `--networks` to run fewer) | `--smoke` |
| `run_4c_digit_correlations.py` | part 4's (and 4b's) saved weights | ~15–25 min (18–22 frozen tests of 1000 images) | `--smoke` (part 4's smoke weights) |
| `run_5_random_init.py` | snnlab, the exp022 bank, MNIST | ~2 h for 10 s, 4 workers (`--networks ping`: ~1 h; `--seconds 20`: ~2×) | `--smoke` (~10 min with calibration) |
| `run_6_ping_sharpness.py` | part 3's saved PING runs; NumPy, SciPy | ~1 min (reads saved spikes and weights) | `--plots-only` (figures again) |
| `run_7_steady_state.py` | parts 4 and 4b's saved runs (loads them, never runs them again) | PING ~12-13 h, COBA after it, both within ~15-18 h with 6 runs side by side (~20 million plastic steps) | `--smoke` (minutes) |
| `run_final.py` | parts 4 and 4b's summaries and saved 50-s runs; snnlab (spectra only) | ~2–5 min | — |

The three scripts are independent; run them in any order or side by side. Useful options:
`run_1_papers.py --parts vr_fig5 gutig_fig2bc`, `run_2_parameters.py --seconds 20`,
`run_3_networks.py --stream both` (adds the one-digit stream), `--rerun` (simulate again);
`run_4_long.py --stream one_digit|both`, `--workers 3` (if memory or cores are short),
`--networks ping` (PING only: saved COBA runs ignored, missing ones not simulated; the notebook then
plots PING only; also for `run_4b_slow_ads.py`).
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

**Part 4 — the same networks for 50 s** (`run_4_long.py`): 250 presentations; the first 50 are
Part 3's stream, then 200 new images (25 per digit in all, none repeated). Test accuracy every 5 s;
weight correlation with the trained weights after every presentation; E rate in 1-s blocks; weight
distributions at 0, 10 and 50 s; forgetting against weight decorrelation. The changed weights at
10 s and 50 s are saved in `data/4_rule_comparison/4_long/weights/<stream>/<network>__<variant>.npz`
(keys `w_0s`, `w_10s`, `w_50s`; float32 [784, 1024], µS; the script's docstring shows how to test
them). Every 5-s snapshot stays in `4_long/cache/`.

**Part 4b — van Rossum + ADS with the papers' ordering** (`run_4b_slow_ads.py`): parts 3 and 4 run
STDP 10× and ADS 100× faster than the papers, which makes ADS as fast as STDP or faster (paper: ADS
10–30× slower). Part 4b gives ADS the same 10× as STDP (sensor 10 s, ~100–250 s to settle) on part 4's
stream and cache, so only one new run per network is simulated. It also measures, for part 4's van
Rossum runs, how far each cell's rate stays from its goal (5-s windows). Run it after part 4; if run
first, run it again afterwards (it then only loads). Notebook: Figure 18.

**Part 4d — van Rossum without his noise** (`run_4d_controls.py`, 3 Dec 2026): both final van Rossum
variants again for 50 s with sigma = 0: `vr_no_noise` (STDP) and `vr_ads_slow_no_noise` (STDP + ADS at 10x,
as 4b). Same stream, cache, STDP and ADS parameters as parts 4 and 4b. Gütig's rule has no noise and calcium runs
without its paper's noise, so this gives deterministic versions of all three rules. Section 3's 10-s version showed
that the noise changes neither the accuracy nor the pull towards w* (`rule_speed_matching.ipynb`, §11). Output
`4_long/controls_<stream>.npz/.json` and weight records. `run_final.py` adds the two variants when this summary
exists; `final_figures.ipynb` draws van Rossum with noise, without, or both (`VR_NOISE` in its first code cell).

**Part 7 — PING and COBA until every rule has settled** (`run_7_steady_state.py`, `steady_state_ping.ipynb`;
3 Dec 2026). Weights: exp022's rate-penalty cells ping__rt25hz__seed42 and coba__rt25hz__seed42 (one-sided
quadratic penalty above 25 Hz, final epoch). Every matrix the networks use is bit-identical to the export in
`data/exp022-rate_penalty_training/` (checked 3 Dec; the script checks again before it simulates), so parts 3-6
already ran on these weights and w* (0.0353 uS PING, 0.0239 uS COBA), mu, lambda and the ADS goals stay.
At 50 s only some rules had settled: calcium in both networks, and van Rossum (noise) in COBA. Part 7 runs the
rest until they settle, without running anything again. PING: vR and vR + ADS 100x continued to 200 s; vR
without noise (± ADS 100x) 200 s; Gütig lambda x5 300 s (rule time 1500 s) and x2.5 200 s (the check); frozen
to 300 s. COBA: vR not run (settled); vR without noise 0-50 s; vR + ADS 100x continued to 200 s; vR + ADS
100x without noise 200 s; Gütig x5 and x2.5 200 s; frozen to 200 s. Calcium, Gütig x1 and ADS 10x are read
only. Lengths and reasons in the script (MODES). PING's runs are queued first. Runs are made in 50-s
segments, each saved when done; a segment restarts from the saved weights and ADS sensor (exact), the ADS
integral rebuilt from the saved spikes, the same input spikes, neurons and traces at rest (the frozen
network restarts the same way). lambda only shortens Gütig's way to the weights his drift heads for (and adds
spread ~sqrt(lambda)), so his runs are read on rule time lambda*t; x2.5 and x5 must agree where they meet.
Recorded over time: accuracy (every 5 s to 50 s, then every 25 s), the full X->E matrix (every 5 s, then
every 10 s), pull/shift/scatter, histograms, the speed of the weights, 450 single synapses, E/I rates,
rhythm, gamma peak, ISI CV and histograms, cycles, each cell's rate vs its ADS goal. The notebook (`NETWORK`
switch) has Table 3, settled or not by a criterion set beforehand; `--networks <net> --variants <run>
--until <end>` continues an unsettled run. Output `data/4_rule_comparison/7_steady/<network>.npz`.
It replaces `run_4d_controls.py` (same 0-50 s no-noise runs, same cache).

**Part 4c — per-digit forgetting vs per-digit input correlations** (`run_4c_digit_correlations.py`):
tests the weights saved at 10 s and 50 s (parts 4 and 4b) on all 1000 held-out test images (~100 per
digit), and compares each digit's accuracy change with image-level input measures (within-digit image
correlation, correlation of the digit's pixels, overlap with other digits, input per image) and with how
much of the digit's selective drive over E cells the weights kept. Spearman ρ over 10 digits (a quick
look: |ρ| > 0.65 for p < 0.05). snnlab's inputs are independent Poisson trains, so the papers'
spike-time correlations are absent; only co-activation is. Notebook: Figure 19.

**Part 5 — the rules from a random X→E start** (`run_5_random_init.py`): by default (`--init uniform`)
every input weight uniform on [0, high], on a random subset of synapses as large as the trained network's,
with high calibrated so the random frozen network fires at the trained mean E rate (never above the
largest trained weight); `--init uniform_full` uses [0, largest trained weight] everywhere; `--init shuffle`
shuffles each cell's trained weights (the first version, file `5_random/ten_digits.npz`). Parts 3–4's
rules, 10 or 20 s (`--seconds`). Every 2 s: the weights and three accuracies — the network's own readout
(at chance from a random start), the Diehl & Cook assignment score (rises only if cells become
digit-selective) and a linear probe (high even for random weights). Figures 20–21.

**Part 6 — sharpness of the gamma volleys, and whether the weights settle (PING only)**
(`run_6_ping_sharpness.py`): no new simulation; it reads part 3's 10-s PING runs. Cycles are cut at
the I bursts (all I cells fire in one 0.1-ms step); every cycle's E spike times, relative to its I
volley, get a least-squares Gaussian in 0.1-ms bins (the simulation step). The I volley cuts the E
volley at its peak, so σ is the spread of E threshold crossings before inhibition: smaller = sharper.
Each rule is compared with the frozen run on the same presentations (Δσ, 95 % bootstrap per 1-s
block), because the stimulus alone moves σ about 2×. Weight change every 200 ms: distance from the
trained weights, net drift, 1 − correlation, spread of the cells' total input change, speed, and a
convergence test on the full matrices at 0, 5 and 10 s (size ratio and direction cosine of the
0–5 s and 5–10 s changes). Δσ against the weight measures, with the correlation with time beside
it. Figures in `results/`: `6_1_fit_check`, `6_2_sharpness_over_time`, `6_3_weight_change_over_time`,
`6_4_sharpness_vs_weights` (made by the script, not the notebook).

**Final figures** (`run_final_steady.py`, then `final_figures.ipynb`; 4 Dec): the clean set on part 7's
runs, every final variant until it settled (PING 50–300 s, COBA 50–200 s): van Rossum with and without
noise, each ± ADS ×100 (τ_a = 1 s, β = 4e-3, γ = 1e-3; goal = each cell's frozen rate, 0–50 s), Gütig
λ ×1 / ×2.5 / ×5, calcium. Settings table and colour key first; one colour family per rule, the same in
`rule_speed_matching.ipynb` (`style.py`: van Rossum blue, + ADS teal, dark with noise and light dashed
without; Gütig gold → orange → brown for λ ×1, ×2.5, ×5; calcium red; frozen black). Then, PING left and
COBA right: one pair of spikes (Figure 1), rhythmicity, volley width (PING), the weights over time
(distance, pull b, mean), E rate, ISI CV, accuracy against time and against rule time λ·t, weight
histograms trained against end with Gaussian fits on log w, and convergence (10-s weight steps and their
direction cosine, Δb and Δaccuracy per 25 s, the settled table), each with method, reading and a summary.
`run_final_steady.py` computes the volley widths (PING) and the 10-s weight steps (both networks) from
the saved pieces → `final/steady_volleys_ping.npz`, `final/steady_weights_<network>.npz`. Figures:
`results/final_steady/`. In one line: calcium settles in ~10 s and keeps accuracy, rate, rhythm and
volleys; van Rossum settles in COBA and nearly in PING, with the trained pattern flattened (b −0.5 to −0.7)
and the accuracy at 49–53 %; ADS holds the rates but swings; Gütig ×2.5 and ×5 have not settled after
200–300 s (mean weight still rising), and in PING ×5 does not reproduce ×2.5 on rule time.

**Final figures, 50-s version** (`run_final.py`, then `final_figures_50s.ipynb`): the clean set, from the 50-s runs, with
van Rossum + ADS at 10× (part 4b) in place of 100×. No simulation: accuracy, rhythmicity, spectral peak,
ISI CV, weight histograms and weight change are reused from parts 4/4b's summaries; rasters (first and
last 250 ms), ISI histograms and spectra (first and last 2 s), volley width (PING, part 6's method) and a
convergence test (0–25 s against 25–50 s) are computed from the saved runs. Nine figures, each with its
method and w\* above it: rasters, rhythmicity, weights 0 vs 50 s, ISI, volley width, volley width against
weight change, spectra, accuracy, and PING firing rates (1-s bins). Each figure draws all five variants in one panel
per network (PING left, COBA right; PING-only measures in one column); the rasters keep one column per rule.
`VR_NOISE` (first code cell) chooses van Rossum with his noise, without it (part 4d) or both. Figure 11 (added 3 Dec) follows single synapses through the 50-s runs from the 5-s snapshots (`synapse_tracks.py`): trajectories, groups by trained weight, and the change against the trained weight. Figures: `results/final_*.png`. `final_figures_per_rule.ipynb` draws the same figures with one column per rule
(each over the frozen network, PING solid, COBA dotted) plus the two overlays, into `results/final_per_rule/`.

**Speed check** (`speed_match.py`, `rule_speed_matching.ipynb`; 3 Dec 2026): a two-cell bench (one input,
one E cell, many independent copies) that runs the networks' own rule code and parameters on spikes we choose,
to test whether the rules differ only in speed. One pair, pairs at 1–50 Hz, Poisson input onto real E-cell trains,
causal input, relaxation from 0.5/2 w*, the networks' own spikes for 600 synapses (input spikes regenerated with
the networks' encoder and checked by SHA-256; stand-in inputs if snnlab is missing), the λ that would match
Gütig to van Rossum under each criterion, calcium at τ ÷ 1/3/10, and accuracy against distance from part 4.
No network simulation; ~5–8 min. Figures: `results/speed_matching/`.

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
   Part 4b (`run_4b_slow_ads.py`) runs ADS at 10× too, which restores the papers' order.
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
- **Part 4**: 50 s with the same speed-ups ≈ 500 s of the papers' STDP, still short of Gütig's
  convergence. ADS goals are the frozen rates over 50 s (Part 3: 10 s), so `vr_ads` need not repeat
  Part 3 exactly. One stream order and one network pair; the accuracy points share the same 500
  test images, so the curves are smoother than their binomial SD (≈ 1.4 pp) suggests, but single
  points still move by ~1 pp.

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
| `style.py` | colours, line styles and labels of every variant (one colour family per rule, checked for colour-blind separation; shared by all notebooks), the three-column layout (no snnlab) |
| `paper_models.py` | the papers' models in NumPy (part 1) |
| `run_1_papers.py` | part 1 → `data/4_rule_comparison/1_papers/<preset>/` |
| `run_2_parameters.py` | part 2 → `data/4_rule_comparison/2_parameters/summary.npz` |
| `run_3_networks.py` | part 3 → `data/4_rule_comparison/3_networks/<stream>.npz` (cache: section 3's folder) |
| `run_4_long.py` | part 4 → `data/4_rule_comparison/4_long/<stream>.npz`, `4_long/weights/`, cache `4_long/cache/` |
| `run_4b_slow_ads.py` | part 4b → `data/4_rule_comparison/4_long/slow_ads_<stream>.npz`, weights `<network>__vr_ads_slow.npz` |
| `run_4c_digit_correlations.py` | part 4c → `data/4_rule_comparison/4_long/digit_correlations_<stream>.npz`, tests cached in `4_long/digit_eval/` |
| `run_5_random_init.py` | part 5 → `data/4_rule_comparison/5_random/ten_digits_<init>_<seconds>s.npz`, cache `5_random/cache/<init>_<seconds>s/` |
| `run_6_ping_sharpness.py` | part 6 → `data/4_rule_comparison/6_sharpness/<stream>.npz` / `.json`, figures `results/6_*.png` |
| `raster_overlay.py` | rasters of the plastic network over the frozen one (notebook Figure 6; final Figure 1) |
| `run_final.py` | final figures' data → `data/4_rule_comparison/final/<stream>.npz` / `.json` |
| `run_final_steady.py` | final figures' extra data from part 7's saved pieces: volley widths (PING) and 10-s weight steps (both networks) → `data/4_rule_comparison/final/steady_volleys_ping.npz`, `steady_weights_<network>.npz` |
| `final_figures.ipynb` | the final figures on part 7's runs (plots only): settings and colours, one pair, rhythm, volleys, weights, rate, ISI CV, accuracy, histograms with Gaussian fits, convergence → `results/final_steady/` |
| `final_figures_50s.ipynb` | the earlier final figures on the 50-s runs (`run_final.py`), all variants combined per network → `results/final_*.png` |
| `final_figures_per_rule.ipynb` | the same figures with one column per rule → `results/final_per_rule/` |
| `speed_match.py` | two-cell bench: the networks' rules on chosen spikes (NumPy; checked against `common/network_rules.py`, `common/calcium_rule.py`) |
| `rule_speed_matching.ipynb` | are the rules' speeds matched? bench experiments with every final variant (van Rossum ± noise ± ADS ×100, Gütig λ ×1 / ×2.5 / ×5, calcium; settings and colour key first), λ criteria, accuracy against distance on part 7's runs → `results/speed_matching/` |
| `run_4d_controls.py` | part 4d (van Rossum without noise, ± slow ADS) → `4_long/controls_<stream>.npz` / `.json`, weights `<network>__<variant>.npz` |
| `run_7_steady_state.py` | part 7: PING and COBA until each rule settles (continues part 4's runs; vR without noise ± ADS 100x, Gütig lambda x2.5, x5) → `data/4_rule_comparison/7_steady/<network>.npz` / `.json`, 50-s segments in `7_steady/cache/full/<network>/`, weights `7_steady/weights/` |
| `steady_state_ping.ipynb` | part 7's figures (plots only; `NETWORK` = ping or coba): accuracy, pull and scatter against time and rule time, ADS, activity; the lambda check, the settled-or-not table, the restart check → `results/steady_state/` |
| `synapse_tracks.py` | single synapses in the 50-s runs, from the cached 5-s snapshots (final Figure 11; speed notebook §11) |
| `paper_data/vanrossum2000_fig2a_bi_poo_1998.csv` | Bi & Poo (1998) as plotted in van Rossum Fig. 2a, digitized |
| `results/` | the notebook's figures (PNG) |
