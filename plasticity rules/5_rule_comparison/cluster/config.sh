# Part 5 on a cluster: the settings every job script reads (source'd). Edit for your cluster; the job scripts
# themselves are generated (make_jobs.py) and need no editing.

# The repository root (d-mihaila.github.io): the folder that holds "plasticity rules/" and .pingstore/
REPO_ROOT="${REPO_ROOT:-$(cd "$CLUSTER_DIR/../../.." && pwd)}"

# Python with snnlab 0.34.0, torch, numpy and scipy. Default: the repository's uv environment if it exists
# (make it once on the login node: cd "$REPO_ROOT" && uv sync), else `uv run python`.
# Your own environment instead, e.g.: PYTHON="$HOME/venvs/part5/bin/python"
if [ -z "${PYTHON:-}" ]; then
    if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
        PYTHON="$REPO_ROOT/.venv/bin/python"
    else
        PYTHON="uv run python"
    fi
fi

# torch threads per job: the cores SLURM gave the job (--cpus-per-task), else 4
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-4}}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"

# If your cluster needs them:
# module load python/3.12
# export UV_CACHE_DIR="/scratch/$USER/uv-cache"
