# 5 — Rule comparison, calibrated: one scaling for every rule, two target weights

Part 4 compared the three rules with the parameters each paper gives, matched only loosely. Part 5 sets
every rule by one test, **one pair of spikes** (the calibration notebook's Figure 5, part 4's Figure 1).
It also builds the STDP rules around two **target weights**:

- **w\***: the mean trained weight an incoming spike meets (part 4's w\*; PING 0.0353 µS, COBA 0.0239 µS);
- **w_info**: the weight at which the mean number of MNIST input spikes that an E cell receives in one PING gamma
  cycle is just enough to make it fire from rest. The window is 14.4 ms, the median time between I bursts of the
  frozen PING network. The mean is taken over the cells that fire in the frozen network (> 1 Hz), since only they
  get STDP updates. PING 0.0061 µS = 0.17 w\*; COBA 0.0256 µS = 1.07 w\*. Formulas: `parameters.py`, top, and the
  calibration notebook's formulas section.

Van Rossum and Gütig use **nearest-spike pairing** ("restricted"); the triplet rule uses Pfister & Gerstner's
All-to-All interaction (their Nearest-Spike fit is one switch away, `parameters.TRIPLET_PAIRING`). Van Rossum runs
without noise.

**Changed on 11 Dec 2026.** (1) **Pfister & Gerstner's triplet rule** (2006; the full model in the code, run with their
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
| `rule_equations.tex` / `.pdf` | The three rules as run, scaled for size and for speed, with every parameter against the paper; appendix: calcium |
| `calibration_experiments.ipynb` | The trained weights; spikes needed to fire an E cell against weight; MNIST input spikes per window; w_info; one pair of spikes (Figure 5); the drift under uncorrelated firing (Figure 6); one pair's change against the weight before it (Figure 7); w\* and w_info in one figure (Figure 8); the triplet rule against the other two (Figure 9) and where it is matched; Pfister & Gerstner reproduced (Figure 10); the triplet rule's time constants against the gamma cycle (Figure 11); the parameter tables. Rule colours as in `plot_findings.ipynb`; the networks in purple (PING) and green (COBA) |
| `run_plasticity.py` | The 200-s runs in PING and COBA, recorded as in part 7 |
| `run_all.sh` | Runs everything still missing: smoke test, then the 200-s runs (now: ADS ×10 and triplet) |
| `run_calcium.sh` | The four calcium runs only (appendix; done) |
| `plot_findings.ipynb` | The results of the 200-s runs: rasters of the last 250 ms over the frozen network, the weights over time, the weight distributions, rhythmicity, PING's volley width, E rate, ISI CV, accuracy, and a summary table; the method of every figure is written above it |
| `plots.py` | The code of those figures |
| `style.py` | Every colour and line style, for both notebooks: colour = rule (van Rossum blue, + ADS teal, Gütig gold, triplet orange, calcium red, frozen black), w* solid, w_info dotted, calcium rate set solid, pair set dotted; the networks purple (PING) and green (COBA) |

## The runs (`parameters.RUN`), in PING and COBA, 200 s each

| Variant | Rule |
|---|---|
| `vr__w_star`, `vr__w_info` | van Rossum STDP, no noise, nearest spike; fixed point at the target |
| `vr_ads__w_star`, `vr_ads__w_info` | the same + ADS ×10 (per cell; goal: the cell's frozen rate) |
| `gutig__w_star`, `gutig__w_info` | Gütig λ×1, nearest spike; μ puts his fixed point at the target |
| `triplet__w_star`, `triplet__w_info` | Pfister & Gerstner's triplet rule (visual minimal fit, All-to-All, τ_y 114 ms), sliding threshold per cell; A2- = c_d w_t, A3+ per cell (zero drift at its frozen rate) |
| `calcium_fit`, `calcium_rates` | appendix (done, not run by default): Graupner & Brunel, pair set and rate set |
| `frozen` | no plasticity (the reference) |

## How to run

Everything that is still missing, in one go (smoke test first, then the 200-s runs; roughly a day):

```
bash "plasticity rules/5_rule_comparison/run_all.sh"
```

`vr__w_star` is taken from part 7, which ran it with the same parameters (checked before anything runs); COBA's is
continued, 50 → 200 s, with part 7's code. `--no-reuse` runs it here instead. (`vr_ads__w_star` was taken from part 7
too until ADS became ×10; part 7's ran ×100.) Every run already saved is loaded, so after 11 Dec 2026 `run_all.sh`
simulates the four ADS ×10 runs and the four triplet runs. Step by step, from the repository root (`d-mihaila.github.io`):

```
uv run --with jupyterlab jupyter lab "plasticity rules/5_rule_comparison/calibration_experiments.ipynb"   # ~5 min, no snnlab needed
caffeinate -i uv run python "plasticity rules/5_rule_comparison/run_plasticity.py" --smoke && \
caffeinate -i uv run python "plasticity rules/5_rule_comparison/run_plasticity.py"   # what is missing of the 16 plastic runs x 200 s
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
summaries (for the ADS goals). It was written without snnlab at hand, so run `--smoke` first. Options:
`--networks`, `--variants`, `--workers`, `--threads`, `--rerun`, `--summary-only`.

Output: `data/5_rule_comparison/runs/` (segments in `cache/`, `<network>.npz/.json` stitched, `weights/`).
Figures: `5_rule_comparison/results/`.

**The triplet rule across the 50-s restarts.** Its sliding threshold's sensor (τ_r = 5 s) is not in snnlab's checkpoint
either. At every restart `run_plasticity.py` rebuilds it from every E spike so far (part 7's `sensor_state`, the same
update as ADS's sensor) and hands it to `common/triplet_rule.py` (`INITIAL_RATE`); a continuation that does not start
from it stops with an error. `common/triplet_rule.test_triplet_rule()` checks the network rule against the bench
(`rules.run_triplet`; equal to ~1e-14 µS, needs torch but not snnlab).
