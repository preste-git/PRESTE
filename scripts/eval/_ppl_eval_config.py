from __future__ import annotations

import sys
from pathlib import Path

from _eval_common import (
    DEFAULT_ALPHA,
    DEFAULT_MODEL_PRESET_NAMES,
    DEFAULT_TYPE_CONFIG_LABELS,
    build_eval_base_dir,
)


SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPTS_DIR = SCRIPT_DIR.parent / "train"
if str(TRAIN_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_SCRIPTS_DIR))

from _finetune_config import get_dataset_preset  # noqa: E402


DEFAULT_DATASET_PRESET_NAME = "wikitext"
DEFAULT_DATASET_PRESET = get_dataset_preset(DEFAULT_DATASET_PRESET_NAME)
DEFAULT_EVAL_ARGS = {
    "seed": 42,
    "per_device_train_batch_size": 1,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 128,
    "save_steps": 20,
    "save_total_limit": 1,
    "weight_decay": 0.1,
    "warmup_ratio": 0.1,
    "logging_steps": 20,
    "block_size": 1024,
}
DEFAULT_EVAL_NAME = "ppl_wikitext"


def build_base_dir(outputs_root: Path, model_output_label: str, alpha: int = DEFAULT_ALPHA) -> Path:
    return build_eval_base_dir(outputs_root, DEFAULT_EVAL_NAME, model_output_label, alpha)
