#!/usr/bin/env bash
# Part 5: every plasticity run that is still missing, 200 s each, in PING and COBA, then each network's record.
#
#   bash "plasticity rules/5_rule_comparison/run_all.sh"        (from the repository root, or from anywhere)
#
# What it runs (parameters.RUN), per network:
#   frozen                          the reference (cheap)
#   vr__w_star                      taken from part 7 (same parameters, checked); COBA continued 50 -> 200 s
#   vr__w_info                      van Rossum, no noise, nearest spike, fixed point at w_info
#   vr_ads__w_star, vr_ads__w_info  the same + ADS x10 (since 11 Dec 2026; the x100 runs are archived in
#                                   data/5_rule_comparison/runs/archive_ads_x100_2026-12-11/)
#   gutig__w_star, gutig__w_info    Gütig lambda x1, nearest spike, fixed point at w* / w_info
#   triplet__w_star, triplet__w_info  the triplet rule (minimal, nearest spike, sliding threshold), steps sized by w* / w_info
# Every run already saved is loaded, not simulated again: after 11 Dec 2026 that leaves the four ADS x10 runs and the
# four triplet runs (8 x 200 s; ~half a day with 6 side by side). The calcium runs (appendix) are not run by default;
# their saved runs stay in each network's record.
# A stopped run restarts where it stopped: every saved 50-s segment is loaded, never simulated again.
# Output: plasticity rules/data/5_rule_comparison/runs/  (ping.npz/.json, coba.npz/.json, weights/, cache/)
set -euo pipefail
cd "$(dirname "$0")/../.."  # the repository root
SCRIPT="plasticity rules/5_rule_comparison/run_plasticity.py"
echo "== 1/2: smoke test (4 s per run, 64 test images; minutes) =="
uv run python "$SCRIPT" --smoke
echo "== 2/2: the 200-s runs =="
caffeinate -i uv run python "$SCRIPT" "$@"
