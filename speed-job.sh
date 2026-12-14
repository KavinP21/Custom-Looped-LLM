#!/usr/bin/env bash
set -euo pipefail
upgrade="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$upgrade")"
cd "$root"
if [[ -f training20b/pace/modules.local.sh ]]; then
  source training20b/pace/modules.local.sh
fi
export PYTHONPATH="$upgrade"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export TORCHINDUCTOR_CACHE_DIR="$root/cache/inductor"
# Enter the isolated code directory so the original working directory does
# not precede the upgraded package on Python's module search path.
cd "$upgrade"
exec "$root/.venv-ice/bin/python" "$@"
