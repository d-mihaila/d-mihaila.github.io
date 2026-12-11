#!/usr/bin/env bash
# Part 5: the four calcium runs, new, each 200 s from the trained (frozen-network) weights at 0 s:
#   calcium_fit    pair set (fitted to Figure 5)         PING and COBA
#   calcium_rates  rate set (Figure 6 shape, peak 3 %)   PING and COBA
# then the record of both networks (runs/ping.npz, runs/coba.npz) with every STDP run that is already saved.
#
#   bash "plasticity rules/5_rule_comparison/run_calcium.sh"        (from anywhere)
#
# The 50-s segments now carry rho across each restart (rebuilt exactly from the weights), and every calcium segment
# has a new cache key (calcium/v2), so nothing of the earlier calcium runs is used. A segment stops with an error if
# rho was not restored, or if any synapse leaves the rule's range (0.31-1.69 x its trained weight).
# Extra arguments go to the 200-s step (e.g. --threads 3). A stopped run restarts from its last saved segment.
set -euo pipefail
cd "$(dirname "$0")/../.."  # the repository root
SCRIPT="plasticity rules/5_rule_comparison/run_plasticity.py"
echo "== 1/2: smoke test of the calcium runs (2 s + 2 s each, 64 test images; minutes) =="
uv run python "$SCRIPT" --smoke --variants calcium_fit calcium_rates
echo "== 2/2: the four 200-s calcium runs =="
caffeinate -i uv run python "$SCRIPT" --variants calcium_fit calcium_rates --workers 4 --threads 2 "$@"
