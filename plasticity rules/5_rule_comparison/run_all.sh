#!/usr/bin/env bash
# Part 5: every plasticity run that is still missing, 200 s each, in PING, COBA and COBA + inhibition, then each
# network's record. On one machine; for a cluster (one job per run) see cluster/README.md.
#
#   bash "plasticity rules/5_rule_comparison/run_all.sh"        (from the repository root, or from anywhere)
#
# What it runs (parameters.RUN), per network; every rule in the universal form since the matching (11 Dec 2026) (All-to-All,
# Bi & Poo's 16.8 / 33.7 ms window, the matched window at the target; plasticity_matching.ipynb):
#   frozen                          the reference (cheap)
#   vr__w_star, vr__w_info          van Rossum, no noise, equilibrium at w* / w_info
#   vr_ads__w_star, vr_ads__w_info  the same + ADS x10 (the x100 runs are archived in
#                                   data/5_rule_comparison/runs/archive_ads_x100_2026-12-11/)
#   gutig__w_star, gutig__w_info    Gütig (alpha_eff = 1.05), equilibrium at w* / w_info
#   triplet_hip__w_star             the triplet rule, hippocampal fit, sliding threshold, step size from w*
#   triplet_vis__w_star             the triplet rule, visual-cortex fit, sliding threshold, step size from w*
# Networks (15 Dec 2026): PING, COBA and COBA + inhibition (exp171's student; its PING teacher and its frozen first 50 s,
# which set its goals, are made first by --prepare, ~30-60 min). Nothing saved before the matching (11 Dec 2026)
# matches these parameters, so all 24 plastic runs are simulated (8 x 3 x 200 s; about 1.5 days with 6 side by side).
# Optional: --variants triplet_hip__w_info. The calcium runs (appendix) are not run by default; their saved runs stay
# in each network's record. A stopped run restarts where it stopped: every saved 50-s segment is loaded, never
# simulated again.
# Output: plasticity rules/data/5_rule_comparison/runs/  (<network>.npz/.json, weights/, cache/, prepare.json)
set -euo pipefail
cd "$(dirname "$0")/../.."  # the repository root
SCRIPT="plasticity rules/5_rule_comparison/run_plasticity.py"
echo "== 1/3: prepare (COBA + inhibition's teacher and goals, the trained tests; loaded when done before) =="
caffeinate -i uv run python "$SCRIPT" --prepare
echo "== 2/3: smoke test (4 s per run, 64 test images; minutes) =="
uv run python "$SCRIPT" --smoke
echo "== 3/3: the 200-s runs =="
caffeinate -i uv run python "$SCRIPT" "$@"
