#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

TRAIN_RUN="train_stablelm_small_alpaca_1024"
MODEL_OUTPUT_LABEL="stablelm_small"
LEARNING_RATE="0.0001"

# Edit these directly before running.
CUDA_VISIBLE_DEVICES_VALUE="1"
TYPE_CONFIGS=(
  #"MXFP8-MXFP8"
  "PRESTE6-PRESTE6"
  #"BF16-BF16"
  #"PRESTE8-PRESTE8"
)
CHECKPOINTS=(
  #"800"
  "100"
)

# Optional extras.
EXTRA_ARGS=(
  # "--task" "openbookqa"
  # "--task" "hellaswag"
  # "--dry-run"
)

for type_config in "${TYPE_CONFIGS[@]}"; do
  for checkpoint in "${CHECKPOINTS[@]}"; do
    echo "Running StableLM LoRA lm_eval: type_config=${type_config}, checkpoint=${checkpoint}"

    python scripts/eval/run_lm_eval_lora.py \
      --train-run "$TRAIN_RUN" \
      --model-output-label "$MODEL_OUTPUT_LABEL" \
      --learning-rate "$LEARNING_RATE" \
      --cuda-visible-devices "$CUDA_VISIBLE_DEVICES_VALUE" \
      --type-config "$type_config" \
      --checkpoint "$checkpoint" \
      "${EXTRA_ARGS[@]}"
  done
done
