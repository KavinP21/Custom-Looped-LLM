#!/usr/bin/env bash
set -euo pipefail

MODE="${1:?Missing mode (data|train)}"
WORKSPACE="${2:?Missing workspace root}"
KIT_DIR="${3:?Missing kit directory}"
DATA_DIR="${4:-data/posttrain}"
OUTPUT_DIR="${5:-runs/posttrain}"
CHECKPOINT="${6:-}"
GRPO_STEPS="${7:-400}"

cd "$WORKSPACE"

if [[ -f training20b/pace/modules.local.sh ]]; then
  source training20b/pace/modules.local.sh
fi

export HF_HOME="$WORKSPACE/cache/huggingface"
export TOKENIZERS_PARALLELISM=true
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export TORCHINDUCTOR_CACHE_DIR="$WORKSPACE/cache/inductor"
export NLTK_DATA="$WORKSPACE/assets/nltk_data"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$KIT_DIR:${PYTHONPATH:-}"
mkdir -p "$HF_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$WORKSPACE/logs"

PYTHON="$WORKSPACE/.venv-ice/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Expected ICE virtualenv at $PYTHON" >&2
  exit 1
fi

if [[ "$MODE" == "data" ]]; then
  exec "$PYTHON" "$KIT_DIR/prepare_posttrain_data.py" \
    --output-dir "$WORKSPACE/$DATA_DIR"
elif [[ "$MODE" == "train" ]]; then
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  ARGS=(
    "$KIT_DIR/ice_posttrain.py" run-all
    --workspace "$WORKSPACE"
    --data-dir "$DATA_DIR"
    --output-dir "$OUTPUT_DIR"
    --grpo-steps "$GRPO_STEPS"
  )
  if [[ -n "$CHECKPOINT" ]]; then
    ARGS+=(--checkpoint "$CHECKPOINT")
  fi
  exec "$PYTHON" "${ARGS[@]}"
else
  echo "Unknown mode: $MODE (expected data or train)" >&2
  exit 1
fi
