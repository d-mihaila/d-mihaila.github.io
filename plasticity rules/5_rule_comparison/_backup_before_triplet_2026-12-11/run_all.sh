#!/usr/bin/env bash
# Part 5: every plasticity run that is still missing, 200 s each, in PING and COBA, then each network's record.
#
#   bash "plasticity rules/5_rule_comparison/run_all.sh"        (from the repository root, or from anywhere)
#
# What it runs (parameters.RUN), per network:
#   frozen                          the reference (cheap)
#   vr__w_star, vr_ads__w_star      taken from part 7 (same parameters, checked); COBA without ADS continued 50 -> 200 s
#   vr__w_info, vr_ads__w_info      van Rossum, no noise, nearest spike, fixed point at w_info (+- ADS x100)
#   gutig__w_star, gutig__w_info    Gütig lambda x1, nearest spike, fixed point at w* / w_info
#   calcium_fit, calcium_rates      Graupner & Brunel: pair set (Figure 5) and rate set (Figure 6, pair peak 3 %)
# = 12 new 200-s plastic runs + 150 s of one part-7 run. Roughly a day with 6 runs side by side (PING's first).
# A stopped run restarts where it stopped: every saved 50-s segment is loaded, never simulated again.
# Output: plasticity rules/data/5_rule_comparison/runs/  (ping.npz/.json, coba.npz/.json, weights/, cache/)
set -euo pipefail
cd "$(dirname "$0")/../.."  # the repository root
SCRIPT="plasticity rules/5_rule_comparison/run_plasticity.py"
echo "== 1/2: smoke test (4 s per run, 64 test images; minutes) =="
uv run python "$SCRIPT" --smoke
echo "== 2/2: the 200-s runs =="
caffeinate -i uv run python "$SCRIPT" "$@"
