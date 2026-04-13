from __future__ import annotations

from pathlib import Path

from _eval_common import (
    DEFAULT_ALPHA,
    DEFAULT_MODEL_PRESET_NAMES,
    DEFAULT_TYPE_CONFIG_LABELS,
    build_eval_base_dir,
)


DEFAULT_TASKS = (
    "openbookqa",
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "winogrande",
)
DEFAULT_BATCH_SIZE = "auto:1"
DEFAULT_MODEL_ARGS = {
    "dtype": "float",
    "trust_remote_code": "True",
    "use_cache": "False",
    "device_map": "auto",
    "attn_implementation": "eager",
}
DEFAULT_EVAL_NAME = "lm_eval"


def build_base_dir(outputs_root: Path, model_output_label: str, alpha: int = DEFAULT_ALPHA) -> Path:
    return build_eval_base_dir(outputs_root, DEFAULT_EVAL_NAME, model_output_label, alpha)


def build_model_args(model_name_or_path: str) -> str:
    model_args = [("pretrained", model_name_or_path), *DEFAULT_MODEL_ARGS.items()]
    return ",".join(f"{key}={value}" for key, value in model_args)
