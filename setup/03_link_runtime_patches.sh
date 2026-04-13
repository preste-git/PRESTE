#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PRESTE_ROOT="${PRESTE_ROOT:-$ROOT_DIR}"
TRANSFORMERS_DIR="${TRANSFORMERS_DIR:-$PRESTE_ROOT/third_party/src/transformers}"
PEFT_DIR="${PEFT_DIR:-$PRESTE_ROOT/third_party/src/peft}"
ACCELERATE_DIR="${ACCELERATE_DIR:-$PRESTE_ROOT/third_party/src/accelerate}"
THIRD_PARTY_RUNTIME_DIR="${THIRD_PARTY_RUNTIME_DIR:-$PRESTE_ROOT/runtime/third_party_conda_env}"

if [[ -d "$PRESTE_ROOT/runtime/conda_env" ]]; then
  RUNTIME_DIR="$PRESTE_ROOT/runtime/conda_env"
elif [[ -d "$PRESTE_ROOT/conda_env" ]]; then
  RUNTIME_DIR="$PRESTE_ROOT/conda_env"
else
  echo "Runtime patch directory not found under $PRESTE_ROOT" >&2
  exit 1
fi

LLAMA_SRC="$RUNTIME_DIR/modeling_llama_qlora.py"
STABLELM_SRC="$RUNTIME_DIR/modeling_stablelm_qlora.py"
LORA_LAYER_SRC="$RUNTIME_DIR/lora_layer.py"
ACCELERATE_OPTIMIZER_SRC="$THIRD_PARTY_RUNTIME_DIR/accelerate/optimizer.py"

LLAMA_DST="$TRANSFORMERS_DIR/src/transformers/models/llama/modeling_llama.py"
STABLELM_DST="$TRANSFORMERS_DIR/src/transformers/models/stablelm/modeling_stablelm.py"
LORA_LAYER_DST="$PEFT_DIR/src/peft/tuners/lora/layer.py"
ACCELERATE_OPTIMIZER_DST="$ACCELERATE_DIR/src/accelerate/optimizer.py"

require_file() {
  local file_path="$1"
  if [[ ! -e "$file_path" ]]; then
    echo "Missing file: $file_path" >&2
    exit 1
  fi
}

backup_target() {
  local target="$1"
  local backup="${target}.bak.preste"

  if [[ -L "$target" ]]; then
    return
  fi

  if [[ -e "$target" && ! -e "$backup" ]]; then
    cp -a "$target" "$backup"
  fi
}

link_target() {
  local src="$1"
  local dst="$2"

  require_file "$src"
  require_file "$(dirname "$dst")"
  backup_target "$dst"
  rm -f "$dst"
  ln -s "$src" "$dst"
}

require_file "$LLAMA_DST"
require_file "$STABLELM_DST"
require_file "$LORA_LAYER_DST"
require_file "$ACCELERATE_OPTIMIZER_DST"

link_target "$LLAMA_SRC" "$LLAMA_DST"
link_target "$STABLELM_SRC" "$STABLELM_DST"
link_target "$LORA_LAYER_SRC" "$LORA_LAYER_DST"
link_target "$ACCELERATE_OPTIMIZER_SRC" "$ACCELERATE_OPTIMIZER_DST"

echo "Linked runtime patches:"
readlink -f "$LLAMA_DST"
readlink -f "$STABLELM_DST"
readlink -f "$LORA_LAYER_DST"
readlink -f "$ACCELERATE_OPTIMIZER_DST"
