#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-preste}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY_SRC="${THIRD_PARTY_SRC:-$ROOT_DIR/third_party/src}"
TRANSFORMERS_DIR="${TRANSFORMERS_DIR:-$THIRD_PARTY_SRC/transformers}"
PEFT_DIR="${PEFT_DIR:-$THIRD_PARTY_SRC/peft}"
ACCELERATE_DIR="${ACCELERATE_DIR:-$THIRD_PARTY_SRC/accelerate}"
LM_EVAL_DIR="${LM_EVAL_DIR:-$THIRD_PARTY_SRC/lm-evaluation-harness}"
REVISIONS_LOCK="${REVISIONS_LOCK:-$ROOT_DIR/third_party/REVISIONS.lock}"
TORCH_VERSION="${TORCH_VERSION:-2.7.1}"
TORCH_WHL_INDEX_URL="${TORCH_WHL_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
BITSANDBYTES_VERSION="${BITSANDBYTES_VERSION:-0.47.0}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda command not found" >&2
  exit 1
fi

if ! conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
  echo "Conda environment not found: $ENV_NAME" >&2
  echo "Run setup/01_create_preste_env.sh first." >&2
  exit 1
fi

require_dir() {
  local dir_path="$1"
  if [[ ! -d "$dir_path" ]]; then
    echo "Missing directory: $dir_path" >&2
    exit 1
  fi
}

require_dir "$TRANSFORMERS_DIR"
require_dir "$PEFT_DIR"
require_dir "$ACCELERATE_DIR"
require_dir "$LM_EVAL_DIR"
mkdir -p "$(dirname "$REVISIONS_LOCK")"

PIP_CMD=(conda run -n "$ENV_NAME" python -m pip)

"${PIP_CMD[@]}" install --upgrade pip setuptools wheel
"${PIP_CMD[@]}" uninstall -y transformers peft accelerate lm-eval || true

"${PIP_CMD[@]}" install "torch==$TORCH_VERSION" --index-url "$TORCH_WHL_INDEX_URL"
"${PIP_CMD[@]}" install \
  "bitsandbytes==$BITSANDBYTES_VERSION" \
  deepspeed==0.14.4 \
  datasets==2.20.0 \
  evaluate==0.4.0 \
  tokenizers==0.19.1 \
  huggingface-hub==0.24.5 \
  safetensors==0.4.4 \
  sentencepiece==0.1.99 \
  numpy==1.26.4 \
  scipy==1.14.0 \
  pandas==2.2.2 \
  pyarrow==17.0.0 \
  protobuf==4.25.4 \
  tqdm==4.66.5

"${PIP_CMD[@]}" install -e "$TRANSFORMERS_DIR"
"${PIP_CMD[@]}" install -e "$PEFT_DIR"
"${PIP_CMD[@]}" install -e "$ACCELERATE_DIR"
"${PIP_CMD[@]}" install -e "$LM_EVAL_DIR"

{
  for entry in \
    "transformers:$TRANSFORMERS_DIR" \
    "peft:$PEFT_DIR" \
    "accelerate:$ACCELERATE_DIR" \
    "lm-evaluation-harness:$LM_EVAL_DIR"
  do
    name="${entry%%:*}"
    dir_path="${entry#*:}"
    remote_url="unknown"
    commit_sha="unknown"

    if [[ -d "$dir_path/.git" ]]; then
      remote_url="$(git -C "$dir_path" remote get-url origin 2>/dev/null || echo unknown)"
      commit_sha="$(git -C "$dir_path" rev-parse HEAD 2>/dev/null || echo unknown)"
    fi

    printf "%s %s %s\n" "$name" "$remote_url" "$commit_sha"
  done
} > "$REVISIONS_LOCK"

cat <<EOF
Python package install complete for env: $ENV_NAME

Recorded source revisions in:
  $REVISIONS_LOCK

Installed PyTorch:
  torch==$TORCH_VERSION
  index-url=$TORCH_WHL_INDEX_URL

Installed bitsandbytes:
  bitsandbytes==$BITSANDBYTES_VERSION
EOF
