#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-preste}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11.9}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY_SRC="$ROOT_DIR/third_party/src"
REVISIONS_LOCK="${REVISIONS_LOCK:-$ROOT_DIR/third_party/REVISIONS.lock}"

TRANSFORMERS_REPO_URL="${TRANSFORMERS_REPO_URL:-https://github.com/huggingface/transformers.git}"
PEFT_REPO_URL="${PEFT_REPO_URL:-https://github.com/huggingface/peft.git}"
ACCELERATE_REPO_URL="${ACCELERATE_REPO_URL:-https://github.com/huggingface/accelerate.git}"
LM_EVAL_REPO_URL="${LM_EVAL_REPO_URL:-https://github.com/EleutherAI/lm-evaluation-harness.git}"

TRANSFORMERS_REF_DEFAULT="v4.45.0"
PEFT_REF_DEFAULT="v0.12.0"
ACCELERATE_REF_DEFAULT="v0.33.0"
LM_EVAL_REF_DEFAULT="v0.4.5"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda command not found" >&2
  exit 1
fi

if conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
  echo "Conda environment already exists: $ENV_NAME"
else
  conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" pip git ninja cmake -y
fi

lookup_locked_ref() {
  local package_name="$1"
  if [[ ! -f "$REVISIONS_LOCK" ]]; then
    return 0
  fi
  awk -v pkg="$package_name" '$1 == pkg {print $3}' "$REVISIONS_LOCK" | head -n 1
}

TRANSFORMERS_REF="${TRANSFORMERS_REF:-$(lookup_locked_ref transformers)}"
PEFT_REF="${PEFT_REF:-$(lookup_locked_ref peft)}"
ACCELERATE_REF="${ACCELERATE_REF:-$(lookup_locked_ref accelerate)}"
LM_EVAL_REF="${LM_EVAL_REF:-$(lookup_locked_ref lm-evaluation-harness)}"

TRANSFORMERS_REF="${TRANSFORMERS_REF:-$TRANSFORMERS_REF_DEFAULT}"
PEFT_REF="${PEFT_REF:-$PEFT_REF_DEFAULT}"
ACCELERATE_REF="${ACCELERATE_REF:-$ACCELERATE_REF_DEFAULT}"
LM_EVAL_REF="${LM_EVAL_REF:-$LM_EVAL_REF_DEFAULT}"

clone_if_missing() {
  local repo_url="$1"
  local target_dir="$2"

  if [[ -d "$target_dir/.git" ]]; then
    echo "Repository already exists: $target_dir"
    return
  fi

  if [[ -e "$target_dir" ]]; then
    echo "Target path exists but is not a git repo: $target_dir" >&2
    exit 1
  fi

  git clone "$repo_url" "$target_dir"
}

checkout_if_requested() {
  local target_dir="$1"
  local ref="$2"

  if [[ -z "$ref" ]]; then
    return
  fi

  if [[ ! -d "$target_dir/.git" ]]; then
    echo "Cannot checkout ref because git repo is missing: $target_dir" >&2
    exit 1
  fi

  git -C "$target_dir" fetch --all --tags
  git -C "$target_dir" checkout "$ref"
}

mkdir -p \
  "$THIRD_PARTY_SRC" \
  "$ROOT_DIR/.cache/huggingface" \
  "$ROOT_DIR/.cache/torch_extensions"

if [[ "${CLONE_SOURCES:-0}" == "1" ]]; then
  clone_if_missing "$TRANSFORMERS_REPO_URL" "$THIRD_PARTY_SRC/transformers"
  clone_if_missing "$PEFT_REPO_URL" "$THIRD_PARTY_SRC/peft"
  clone_if_missing "$ACCELERATE_REPO_URL" "$THIRD_PARTY_SRC/accelerate"
  clone_if_missing "$LM_EVAL_REPO_URL" "$THIRD_PARTY_SRC/lm-evaluation-harness"

  checkout_if_requested "$THIRD_PARTY_SRC/transformers" "$TRANSFORMERS_REF"
  checkout_if_requested "$THIRD_PARTY_SRC/peft" "$PEFT_REF"
  checkout_if_requested "$THIRD_PARTY_SRC/accelerate" "$ACCELERATE_REF"
  checkout_if_requested "$THIRD_PARTY_SRC/lm-evaluation-harness" "$LM_EVAL_REF"
fi

cat <<EOF
Environment bootstrap complete.

Source clone commands:
  git clone $TRANSFORMERS_REPO_URL $THIRD_PARTY_SRC/transformers
  git clone $PEFT_REPO_URL $THIRD_PARTY_SRC/peft
  git clone $ACCELERATE_REPO_URL $THIRD_PARTY_SRC/accelerate
  git clone $LM_EVAL_REPO_URL $THIRD_PARTY_SRC/lm-evaluation-harness

Recommended checkout commands after clone:
  git -C $THIRD_PARTY_SRC/transformers checkout ${TRANSFORMERS_REF:-<transformers-ref>}
  git -C $THIRD_PARTY_SRC/peft checkout ${PEFT_REF:-<peft-ref>}
  git -C $THIRD_PARTY_SRC/accelerate checkout ${ACCELERATE_REF:-<accelerate-ref>}
  git -C $THIRD_PARTY_SRC/lm-evaluation-harness checkout ${LM_EVAL_REF:-<lm-eval-ref>}

Ref sources:
  - populate $REVISIONS_LOCK and rerun this script
  - or rely on the built-in defaults:
    transformers=$TRANSFORMERS_REF_DEFAULT
    peft=$PEFT_REF_DEFAULT
    accelerate=$ACCELERATE_REF_DEFAULT
    lm-evaluation-harness=$LM_EVAL_REF_DEFAULT

To run cloning inside this script:
  CLONE_SOURCES=1 $ROOT_DIR/setup/01_create_preste_env.sh

Environment variable policy:
  - setup scripts do not write activate/deactivate hooks
  - setup scripts do not export runtime environment variables
  - keep shell environment management in ~/.zshrc

If you manually delete the '$ENV_NAME' conda env, rerun this script first.

Next steps:
1. conda activate $ENV_NAME
2. Clone source repos under:
   $THIRD_PARTY_SRC
3. Run:
   $ROOT_DIR/setup/02_install_python_packages.sh
4. Run:
   $ROOT_DIR/setup/03_link_runtime_patches.sh
5. Verify imports and symlink targets manually in the activated shell.
EOF
