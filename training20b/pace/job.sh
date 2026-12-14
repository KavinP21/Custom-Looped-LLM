#!/usr/bin/env bash
set -euo pipefail
# sbatch receives resource settings from submit.py; no literal $VAR directives.
cd "${3:?Missing extracted package directory}"
TASK="$1"
CONFIG="$2"
if [[ -f training20b/pace/modules.local.sh ]]; then
  source training20b/pace/modules.local.sh
fi
export HF_HOME="$PWD/cache/huggingface"
export TOKENIZERS_PARALLELISM=true
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor"
export NLTK_DATA="$PWD/assets/nltk_data"
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$TORCHINDUCTOR_CACHE_DIR"
if [[ "$TASK" == setup ]]; then
  exec bash training20b/pace/setup.sh
fi
if [[ ! -x .venv-ice/bin/python ]]; then
  echo 'The setup job must complete first.' >&2
  exit 1
fi
if [[ "$TASK" != prepare && "$TASK" != sources ]]; then
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
fi
# exec lets the batch-shell USR1/TERM signal reach the Python checkpoint handler.
exec .venv-ice/bin/python -m training20b.pace.run "$TASK" --config "$CONFIG"
