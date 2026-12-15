# 5 — Rule comparison, matched: one window, one interaction, one speed, two target weights

Part 4 compared the rules with the parameters each paper gives, matched only loosely. Part 5 makes them
**comparable** (`plasticity_matching.ipynb`, `rule_equations.pdf`; since the matching (11 Dec 2026)):

- **one physiological window**: Bi & Poo's (1998/2001; cultured hippocampal neurons), τ₊ = 16.8 ms and τ₋ = 33.7 ms for
  every rule, and at the target weight the same per-pair change, +10.08 % / −5.03 % of w_t at Δt → 0 (Bi & Poo's
  per-pair change made equal-area, so that the target is each pair rule's equilibrium, ×10 for speed);
- **one interaction**: All-to-All for every rule (the only one for which that equilibrium does not depend on the rates);
- what is left different is what the comparison is about: the weight dependence (van Rossum, Gütig), the rate and
  pattern dependence (the triplet rule's two fits) and homeostasis (ADS; the triplet rule's sliding threshold).

The STDP rules are built around two **target weights**:

- **w\***: the mean trained weight an incoming spike meets (part 4's w\*; PING 0.0353 µS, COBA 0.0239 µS);
- **w_info**: the weight at which the mean number of MNIST input spikes that an E cell receives in one PING gamma
  cycle is just enough to make it fire from rest. The window is 14.4 ms, the median time between I bursts of the
  frozen PING network. The mean is taken over the cells that fire in the frozen network (> 1 Hz), since only they
  get STDP updates. PING 0.0061 µS = 0.17 w\*; COBA 0.0256 µS = 1.07 w\*. Formulas: `parameters.py`, top, and the
  calibration notebook's formulas section.

Van Rossum runs without noise.

**Added 15 Dec 2026: COBA + inhibition in the runs, and cluster scripts.** `run_plasticity.py` runs every variant
in a third network, **COBA + inhibition** (`coba_inh`, exp171's 25-Hz student): its X → E weights are the COBA network's
fine-tuned with artificial Poisson inhibition, one private channel per E cell, whose event size q_j and rate λ_j are
fitted per presentation to the GABA conductance that the trained PING network puts on that cell for the same input
spikes. `common/artificial_inhibition.py` is the snnlab port of `networks.py`'s NumPy version (identical E spikes in
every cell and identical class scores on a test image; trained accuracy 88.0 % on the 500 test images). The
inhibition follows the stimulus, not the student's activity (nothing feeds back from E): it does not counter rate
changes that plasticity causes, as PING's I cells do. Its w\* is 0.0316 µS; its w_info and its ADS / triplet goals
come from its own frozen first 50 s, made by `run_plasticity.py --prepare` before any of its plastic runs. The triplet
rule's two fits run in all three networks. `cluster/` holds one job script per run (27), a prepare and a summary job,
and submitters for SLURM and for a machine without a scheduler (`cluster/README.md`). The van Rossum and Gütig runs
saved on 4–6 Dec predate the matching and are simulated again.

**Changed later on 11 Dec 2026: the universal comparison** (`plasticity_matching.ipynb`). Every rule: All-to-All, Bi & Poo's
time constants, the matched window at its target. Gütig keeps his paper's area ratio α_eff = 1.05 (α on the amplitudes
= 1.05 × 16.8/33.7), μ puts his equilibrium at the target. The triplet rule runs two of Pfister & Gerstner's All-to-All
minimal fits, **hippocampal** (Wang et al. 2005, the target's culture system) and **visual cortex** (Sjöström et al.
2001), with A2- matched, A3+ per cell (its mean window at its goal rate is the matched one) and the sliding threshold's
time constant per cell from the stability of its rate loop (τ_r = 1 / (3 κ_j); PING median 5.9 s / 1.5 s).
`common/network_rules.py` takes two window time constants (`tau_plus_ms`, `tau_minus_ms`; `tau_ms` alone as before),
`common/triplet_rule.py` (v3) one τ_r per cell. **Every earlier run is superseded** (van Rossum and Gütig ran
nearest-spike pairing, 20 ms, ±3 % before the matching): all variants run again, nothing is taken from part 7.

**Changed earlier on 11 Dec 2026.** (1) **Pfister & Gerstner's triplet rule** (2006; the full model in the code, run with their
visual-cortex minimal All-to-All fit, τ_y = 114 ms, and a sliding threshold per E cell) replaces the calcium rule as
part 5's third rule. Its depression per pair is van Rossum's at his target (A2- = c_d w_t), and each cell's A3+ puts
the zero of its drift under uncorrelated firing at the cell's frozen rate (calibration notebook, Figures 5, 6, 9). The
notebook reproduces their Figures 1B-C and 3, the pairing data and their fitting errors with this code (Figure 10), and
sets the time constants against the gamma cycle (Figure 11). The calcium rule moved to the
appendices of `rules.py`, `parameters.py` and `rule_equations.tex`; its runs are done and stay in the records.
(2) **ADS runs ×10** the paper's speed (τ_a = 10 s), as the STDP rules, instead of ×100. Both ADS variants run again;
the ×100 runs are archived in `data/5_rule_comparison/runs/archive_ads_x100_2026-12-11/`. The files as they stood
before are in `_backup_before_triplet_2026-12-11/`.

## Files

| File | What it holds |
|---|---|
| `data_io.py` | All loading and saving: trained weights (exp022 export, or part 4's record without torch), the protocol, MNIST (snnlab's loader or the local copy `data/5_rule_comparison/mnist/`), part 4 and part 7's records (weights, spikes, counts, ADS goals), npz/json writers, figures |
| `rules.py` | The formulas of the three rules (docstring), NumPy versions for one synapse or many (the bench), and the builder for the networks (`network_plasticity`, using `common/network_rules.py` and `common/triplet_rule.py`); the calcium rule in its appendix (`common/calcium_rule.py`) |
| `parameters.py` | Every number. Section 0: w\*, w_info and the one-cell model behind it. Sections 1-3: van Rossum (+ ADS ×10), Gütig, triplet, each against its paper; appendix: calcium (its fits). `VARIANTS` / `RUN`: the runs. `print_tables()` prints everything |
| `rule_equations.tex` / `.pdf` | The universal comparison (Section 0) and every rule as run, matched and scaled for speed, with every parameter against the paper, where it comes from and why; appendix: calcium |
| `plasticity_matching.ipynb` | **The matching** (the matching, 11 Dec 2026): Bi & Poo's window and the matched one (M1); every rule's window at its target (M2); All-to-All against Nearest-Spike and restricted pairing for every rule (M3); every rule against Bi & Poo's weight-dependence data (M4) and on Sjöström's and Wang's protocols (M5); the drift under uncorrelated firing against rate and weight (M6); the triplet rule's sliding threshold and its stability (M7); the parameter tables. ~2 min, no snnlab |
| `calibration_experiments.ipynb` | Its outputs are from before the matching (11 Dec 2026; τ = 20 ms, nearest spike, ±3 %; superseded by `plasticity_matching.ipynb` for the matching; its Figures 1-4 and 8, the targets, still hold). The trained weights; spikes needed to fire an E cell against weight; MNIST input spikes per window; w_info; one pair of spikes (Figure 5); the drift under uncorrelated firing (Figure 6); one pair's change against the weight before it (Figure 7); w\* and w_info in one figure (Figure 8); the triplet rule against the other two (Figure 9) and where it is matched; Pfister & Gerstner reproduced (Figure 10); the triplet rule's time constants against the gamma cycle (Figure 11); the parameter tables. Rule colours as in `plot_findings.ipynb`; the networks in purple (PING) and green (COBA) |
| `run_plasticity.py` | The 200-s runs in PING, COBA and COBA + inhibition, recorded as in part 7; `--prepare` makes COBA + inhibition's teacher and goals first |
| `run_all.sh` | Runs everything still missing on one machine: smoke test, then the 200-s runs (since the matching (11 Dec 2026): all of them) |
| `cluster/` | The same runs as cluster jobs: each plastic run in 2 chained parts (0–100 s, 100–200 s; `--until`) so every job fits a 2-day limit; `make_jobs.py` writes them, `submit_all.sh` (SLURM) or `run_all_local.sh` submits them; `config.sh` to edit; `README.md`. Also the triplet diagnostics' jobs (`submit_diagnostics.sh`) |
| `triplet_diagnostics.py` | Why the triplet rule is so destructive (smoke test, 15 Dec 2026): open-loop drift of every rule from the frozen networks' own spikes, against time-shuffled and Poisson spikes (timing, rate changes); 10-s closed-loop runs of variants (additive pair STDP, no / fast sliding threshold, paper speed); gain or structure (accuracy with each cell's drive restored). Hypotheses H1–H5 in its docstring |
| `run_calcium.sh` | The four calcium runs only (appendix; done) |
| `plot_findings.ipynb` | The results of the 200-s runs: rasters of the last 250 ms over the frozen network, the weights over time, the weight distributions, rhythmicity, PING's volley width, E rate, ISI CV, accuracy, and a summary table; the method of every figure is written above it |
| `plots.py` | The code of those figures |
| `networks.py` | The three networks the rules are tested on, in NumPy (the runs use the snnlab versions: `common/trained_networks.py`, `common/artificial_inhibition.py`) (no torch, no snnlab; snnlab 0.34.0's update equations copied): PING and COBA (exp022, 25-Hz ceiling) and **COBA + inhibition** (exp171's 25-Hz student, its artificial Poisson inhibition fitted per image to the PING network's GABA conductance). Reads exp022's `.pth` without torch; `unpack_exp171()` names the 13 arrays of `data/tensors.npz` and writes `data/5_rule_comparison/networks/coba_inh__rt25hz__seed42.npz/.json` |
| `three_networks.ipynb` | The three networks side by side (15 Dec 2026): what is in exp171's `tensors.npz`; the X → E weights (N1); the artificial inhibition against its PING teacher (N2); rasters on one image (N3, N4); E rate, spectrum and accuracy over 100 test images (N5). ~35 s, no snnlab. Figures: `results/three_networks/` |
| `style.py` | Every colour and line style, for the notebooks: colour = rule (van Rossum blue, + ADS teal, Gütig gold, triplet hippocampal orange, triplet visual cortex magenta, calcium red, frozen black), w* solid, w_info dotted, calcium rate set solid, pair set dotted; the networks purple (PING) and green (COBA) |

## The runs (`parameters.RUN`), in PING, COBA and COBA + inhibition, 200 s each

| Variant | Rule |
|---|---|
| `vr__w_star`, `vr__w_info` | van Rossum STDP, no noise; equilibrium at the target |
| `vr_ads__w_star`, `vr_ads__w_info` | the same + ADS ×10 (per cell; goal: the cell's frozen rate) |
| `gutig__w_star`, `gutig__w_info` | Gütig, α_eff = 1.05; μ puts his equilibrium at the target |
| `triplet_hip__w_star` | the triplet rule, Pfister & Gerstner's hippocampal All-to-All minimal fit (τ_y 40 ms), sliding threshold per cell; step size from w\* |
| `triplet_vis__w_star` | the same with their visual-cortex fit (A2+ = 0, τ_y 114 ms) |
| `triplet_hip__w_info` | optional (`--variants`): the triplet rule has no weight equilibrium, so w_info only sets its step size |
| `calcium_fit`, `calcium_rates` | appendix (done, not run by default): Graupner & Brunel, pair set and rate set |
| `frozen` | no plasticity (the reference) |

Every rule: All-to-All, τ₊ = 16.8 ms, τ₋ = 33.7 ms, at its target +10.08 % / −5.03 % per pair at Δt → 0.

## How to run

Everything that is still missing, in one go (smoke test first, then the 200-s runs; roughly a day):

```
bash "plasticity rules/5_rule_comparison/run_all.sh"
```

Since the matching (11 Dec 2026) nothing is taken from part 7 (its van Rossum ran nearest spike with 20 ms) and every segment's cache
key holds the variant's parameters, so the old segments are not loaded again: `run_all.sh` simulates all 16 plastic
runs (8 variants × 3 networks since 15 Dec 2026). On a cluster: `cluster/README.md`. Step by step, from the repository root (`d-mihaila.github.io`):

```
uv run --with jupyterlab jupyter lab "plasticity rules/5_rule_comparison/plasticity_matching.ipynb"   # ~2 min, no snnlab needed
caffeinate -i uv run python "plasticity rules/5_rule_comparison/run_plasticity.py" --smoke && \
caffeinate -i uv run python "plasticity rules/5_rule_comparison/run_plasticity.py"   # what is missing of the 24 plastic runs x 200 s
```

**Calcium across the 50-s restarts.** The calcium rule's state ρ is not in snnlab's checkpoint. Before 5 Dec 2026
each restart reset ρ to 0.5 and so re-centred every synapse's range on its current weight (PING's rate-set run had
15 % of its synapses outside 0.31–1.69 × trained by 200 s; the other three runs stopped at the start check). Now ρ is
rebuilt exactly from the weights, ρ = (w / w0 − 1) / (b − 1) with w0 = w_trained / (1 + (b − 1) ρ0), and handed to
`common/calcium_rule.py` (`INITIAL_RHO`, off by default), which checks that it starts from those weights. Every
calcium segment is checked to stay inside the rule's range. The four calcium runs were redone from 0 s:

```
bash "plasticity rules/5_rule_comparison/run_calcium.sh"
```

`run_plasticity.py` reuses part 7's stream, test images, segment restarts and records
(`4_rule_comparison/run_7_steady_state.py`, `common/trained_networks.py`). It needs snnlab and part 7's saved
summaries (for PING's and COBA's ADS goals). Run `--smoke` first. Options:
`--networks`, `--variants`, `--workers`, `--threads`, `--rerun`, `--summary-only`, and (15 Dec 2026) `--prepare`,
`--only-listed` (exactly the listed variants; `frozen` may be listed), `--no-record` (cluster jobs).

**COBA + inhibition in the runs** (`common/artificial_inhibition.py`). Per presentation k of the stream: the trained
PING network on the same input spikes, from rest, gives each E cell's inhibitory conductance; its mean μ_j and variance
v_j give q_j = (1 + a) v_j / μ_j and λ_j = μ_j² (1 − a) / (dt (1 + a) v_j), a = e^(−dt/6 ms) (exp171's
`poisson_moment_matched_v1`). The events are drawn with a generator seeded per presentation, so every variant sees the
same inhibition. When the network starts from rest (each 50-s segment's first presentation, every test image) the
conductance starts from exp171's 60-ms prehistory; otherwise it carries over from the presentation before. The tests
fit the teacher on the test images' own input spikes. Its ADS and triplet goals are its frozen rates over 0–50 s (part
5's own frozen run, `data_io.load_ads_goals`). The cache key of its runs holds a fingerprint of its weights, protocol
(refractory timing `legacy_coba`, as exp171 trained it) and inhibition method.

Output: `data/5_rule_comparison/runs/` (segments in `cache/`, `<network>.npz/.json` stitched, `weights/`).
Figures: `5_rule_comparison/results/`.

**The triplet rule across the 50-s restarts.** Its sliding threshold's sensor (τ_r per cell) is not in snnlab's
checkpoint either. At every restart `run_plasticity.py` rebuilds it from every E spike so far (`triplet_sensor`, the
update of part 7's ADS sensor with a time constant per cell) and hands it to `common/triplet_rule.py` (`INITIAL_RATE`);
a continuation that does not start from it stops with an error.

**Checks without snnlab** (need torch): `common/triplet_rule.test_triplet_rule()` and
`common/network_rules.test_network_rule()` run the network rules step by step against the bench (`rules.run_triplet`,
`rules.run_stdp`) with Bi & Poo's two time constants; both agree to ~1e-13 µS or better.
