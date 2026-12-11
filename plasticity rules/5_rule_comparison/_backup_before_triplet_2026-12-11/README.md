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

Both STDP rules (van Rossum, Gütig) now use **nearest-spike pairing**. Van Rossum runs without noise.

## Files

| File | What it holds |
|---|---|
| `data_io.py` | All loading and saving: trained weights (exp022 export, or part 4's record without torch), the protocol, MNIST (snnlab's loader or the local copy `data/5_rule_comparison/mnist/`), part 4 and part 7's records (weights, spikes, counts, ADS goals), npz/json writers, figures |
| `rules.py` | The formulas of the three rules (docstring), NumPy versions for one synapse or many (the bench), and the builder for the networks (`network_plasticity`, using `common/network_rules.py` and `common/calcium_rule.py`) |
| `parameters.py` | Every number. Section 0: w\*, w_info and the one-cell model behind it. Sections 1-3: van Rossum (+ ADS ×100), Gütig, calcium (the fit to Figure 5), each against its paper. `VARIANTS` / `RUN`: the runs. `print_tables()` prints everything |
| `calibration_experiments.ipynb` | The trained weights; spikes needed to fire an E cell against weight; MNIST input spikes per window; w_info; the one-pair scaling and the calcium fit; the drift under uncorrelated firing; one pair's change against the weight before it (Figure 7); w\* and w_info in one figure, with the formulas (Figure 8); the parameter tables. Rule colours as in `plot_findings.ipynb`; the networks in purple (PING) and green (COBA) |
| `run_plasticity.py` | The 200-s runs in PING and COBA, recorded as in part 7 |
| `run_all.sh` | Runs everything still missing: smoke test, then the 200-s runs |
| `run_calcium.sh` | The four calcium runs only (pair and rate set, PING and COBA), new from 0 s; then both records |
| `plot_findings.ipynb` | The results of the 200-s runs: rasters of the last 250 ms over the frozen network, the weights over time, the weight distributions, rhythmicity, PING's volley width, E rate, ISI CV, accuracy, and a summary table; the method of every figure is written above it |
| `plots.py` | The code of those figures |
| `style.py` | Every colour and line style, for both notebooks: colour = rule (van Rossum blue, + ADS teal, Gütig gold, calcium red, frozen black), w* solid, w_info dotted, calcium rate set solid, pair set dotted; the networks purple (PING) and green (COBA) |

## The runs (`parameters.RUN`), in PING and COBA, 200 s each

| Variant | Rule |
|---|---|
| `vr__w_star`, `vr__w_info` | van Rossum STDP, no noise, nearest spike; fixed point at the target |
| `vr_ads__w_star`, `vr_ads__w_info` | the same + ADS ×100 (per cell; goal: the cell's frozen rate) |
| `gutig__w_star`, `gutig__w_info` | Gütig λ×1, nearest spike; μ puts his fixed point at the target |
| `calcium_fit` | Graupner & Brunel, pair set: fitted to one pair of spikes (calibration Figure 5) |
| `calcium_rates` | Graupner & Brunel, rate set: keeps the paper's rate behaviour (Figure 6), pair potentiation scaled up |
| `frozen` | no plasticity (the reference) |

## How to run

Everything that is still missing, in one go (smoke test first, then the 200-s runs; roughly a day):

```
bash "plasticity rules/5_rule_comparison/run_all.sh"
```

`vr__w_star` and `vr_ads__w_star` are taken from part 7, which ran them with the same parameters (checked before
anything runs). Only COBA's `vr__w_star` is continued, 50 → 200 s, with part 7's code. `--no-reuse` runs them
here instead. Step by step, from the repository root (`d-mihaila.github.io`):

```
uv run --with jupyterlab jupyter lab "plasticity rules/5_rule_comparison/calibration_experiments.ipynb"   # ~3 min, no snnlab needed
caffeinate -i uv run python "plasticity rules/5_rule_comparison/run_plasticity.py" --smoke && \
caffeinate -i uv run python "plasticity rules/5_rule_comparison/run_plasticity.py"   # 16 plastic runs x 200 s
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
