# Part 5 on a cluster

Every 200-s plasticity run of part 5 as cluster jobs: 3 networks (PING, COBA, COBA + inhibition) × (frozen + the 8
variants of `parameters.RUN`) = 27 runs. Each plastic run is split into **2 chained jobs** (part 1: 0–100 s, part 2:
100–200 s) so that every job stays well inside a 2-day limit; the frozen runs are one job each. Plus one prepare job
before them and one summary job after them: 51 + 2 jobs. The triplet diagnostics (`triplet_diagnostics.py`) have their
own 26 jobs, submitted separately. The scripts are plain bash with `#SBATCH` lines (bash ignores them), so they also
run without a scheduler.

| File | What it is |
|---|---|
| `config.sh` | **Edit this**: the repository root, the Python to use, threads per job |
| `make_jobs.py` | Writes everything below from `data_io.NETWORKS`, `parameters.RUN` and `triplet_diagnostics.DEFAULT_DIAG`; run it again when those change, or for your cluster's limits (`--parts 1/2/4`, `--time`, `--cpus`, `--mem`, `--partition`, `--account`) |
| `jobs/00_prepare.sh` | First, once: COBA + inhibition's PING teacher on the stream, its frozen first 50 s (its ADS and triplet goals, its w_info), every network's trained test |
| `jobs/<network>__frozen.sh` | The frozen network, 200 s, one job |
| `jobs/<network>__<variant>__part1of2.sh`, `__part2of2.sh` | One plastic run: part 1 simulates to 100 s, part 2 from the last saved segment to 200 s (`--until`) |
| `jobs/99_summary.sh` | Last: `run_plasticity.py --summary-only`, the record of every network |
| `submit_all.sh` | SLURM: prepare → part 1 of every run (`afterok`) → part 2 (`afterany`) → summary (`afterany`) |
| `run_all_local.sh` | No scheduler: the same order; `bash run_all_local.sh 4` runs 4 runs side by side |
| `jobs.tsv` | The list of runs, and which are new, which must run again and why |
| `jobs_diagnostics/`, `submit_diagnostics.sh` | The triplet diagnostics (below) |

## Submitting

From this folder, on the login node:

```
python3 make_jobs.py --partition <yours> --account <yours>   # only if you need those, or other limits
bash submit_all.sh                                           # prints the job ids; logs go to logs/
```

`bash submit_all.sh --no-prepare` submits only the runs and the summary (prepare done already). One job by hand:
`sbatch jobs/coba_inh__triplet_hip__w_star__part1of2.sh` (from this folder). A part that hit its time limit leaves
every finished 50-s segment saved: part 2 starts from there, and submitting a part again continues it.

**Why part 2 runs "afterany".** If part 1 runs out of time, part 2 still starts and simulates everything that is
missing up to 200 s (part 1's unfinished segment included). If part 1 failed with an error, part 2 will most likely fail
the same way; the log says why.

## What runs, and why the old vR / Gütig runs run again

| Network | frozen | vR, vR + ADS, Gütig (w\*, w_info) | triplet hip, triplet vis (w\*) |
|---|---|---|---|
| PING | loaded: its 4 Dec segments' cache keys still match (checked 15 Dec) | **run again** | **new** |
| COBA | as PING | **run again** | **new** |
| COBA + inhibition | **new** (its first 50 s in prepare) | **new** | **new** |

The van Rossum and Gütig runs saved in `data/5_rule_comparison/runs/` are from 4–6 Dec 2026, before the matching
(11 Dec): τ = 20 ms on both sides, nearest-spike / restricted pairing for van Rossum, ±3 % per pair, ADS ×100. Every
rule now runs All-to-All with Bi & Poo's 16.8 / 33.7 ms window and +10.08 % / −5.03 % per pair at its target, and ADS
×10. Every segment's cache key holds the variant's parameters, so the old segments are never loaded for the new
variants (they stay on disk; the ×100 ADS runs are archived in `runs/archive_ads_x100_2026-12-11/`).

## Setting up the cluster copy

The jobs run `run_plasticity.py` from the repository root, as on the laptop. The cluster needs:

1. **The code**: the repository (`d-mihaila.github.io`), with `plasticity rules/` as it is now.
2. **The exp022 bank** `.pingstore/runs/exp022-r039-compute/` at the repository root: `common/trained_networks.py`
   reads the trained PING and COBA networks (and their simulation protocol) from it, as on the laptop.
3. **These data folders** (under `plasticity rules/data/`):
   - `exp022-rate_penalty_training/` (the export; `parameters.py` reads the trained weights from it)
   - `4_rule_comparison/7_steady/ping.npz`, `coba.npz` (PING's and COBA's ADS goals) and
     `4_rule_comparison/final/steady_volleys_ping.npz` (PING's gamma cycle: the window for w_info)
   - `5_rule_comparison/mnist/mnist_test.npz` (the test set; no download needed on a compute node)
   - `5_rule_comparison/networks/coba_inh__rt25hz__seed42.npz` / `.json` (COBA + inhibition's weights)
   - `5_rule_comparison/runs/cache/full/{ping,coba}/frozen__*` if you want the saved frozen runs loaded rather than
     simulated again (optional; ~1 h each otherwise)
4. **Python** with snnlab 0.34.0, torch, numpy, scipy: on the login node `cd <repo> && uv sync` (then `config.sh`
   uses `<repo>/.venv/bin/python`), or set `PYTHON=` in `config.sh` to your own environment.

Before submitting everything, check one job on the login node (minutes): `PART5_EXTRA_ARGS=--smoke bash
jobs/coba__frozen.sh` (any job file works with `--smoke`; a part then runs its share of the 4-s smoke run).

## Time and memory (estimates; check the first jobs' logs)

- One plastic run: 1000 presentations × 2000 steps = 2 million steps. Measured: 24–31 ms per step on one core in
  Claude's workspace (2-core container, 2 runs side by side), ~11.5 ms on the laptop in part 7 (4–6 runs side by
  side). So a run takes ~6–17 h, plus ~16 tests of 500 images (~2–3 min each): each part ~3–10 h, far inside 2 days.
  Runs whose rate runs away (the triplet rule in COBA and COBA + inhibition reached 85–400 Hz in the smoke test) are
  slower per step.
- frozen: ~1.2–2 ms per step (~1 h). prepare: ~30–60 min. summary: ~10–30 min per network, 32 GB.
- 8 GB per run is ample (the test drive of 64 images is ~0.4 GB; COBA + inhibition's inhibition input of 16 images
  ~0.13 GB).

## Output (the same as on the laptop)

`plasticity rules/data/5_rule_comparison/runs/`: `cache/full/<network>/<variant>__<a>-<b>s.npz` (every segment),
`accuracy_<variant>__<a>-<b>s.npz`, `<network>.npz` / `.json` (every variant stitched, from the summary job),
`weights/<network>__<variant>.npz`, `prepare.json`. COBA + inhibition's teacher:
`data/5_rule_comparison/networks/coba_inh_teacher/`. Copy `runs/` back to the laptop for the figures.

After the prepare job, pin COBA + inhibition's w_info: `runs/prepare.json` has it; put it into
`parameters.EXPECTED["coba_inh"]["w_info"]` so that every later run checks it.

## The triplet diagnostics (optional, separate)

`5_rule_comparison/triplet_diagnostics.py` (its docstring lists the hypotheses H1–H5 and what tests each). Results
in `data/5_rule_comparison/triplet_diagnostics/`; `triplet_diagnostics.py summary` prints them.

```
bash submit_diagnostics.sh               # prepare done already
bash submit_diagnostics.sh <job id>      # after the prepare job that submit_all.sh printed
```

- `open_loop.sh`: every rule's drift from the frozen networks' own spikes (real, time-shuffled, Poisson), ~10–30 min
- `closed__<network>__<variant>.sh`: 10-s runs of frozen, vr, additive_pair, triplet_hip, triplet_hip_no_slide,
  triplet_hip_fast_slide, triplet_hip_k1 (21 jobs, ~1–2 h each)
- `renorm__<network>.sh`: gain or structure, on that network's closed-loop runs (after them)
- `record.sh`: the closed-loop records and the printed summary (last)

The same without a scheduler, from the repository root: the commands in `triplet_diagnostics.py`'s docstring.
