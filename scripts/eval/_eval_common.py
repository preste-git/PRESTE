from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
import re


SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPTS_DIR = SCRIPT_DIR.parent / "train"
if str(TRAIN_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_SCRIPTS_DIR))

from _finetune_config import (  # noqa: E402
    DEFAULT_ALPHA as TRAIN_DEFAULT_ALPHA,
    DEFAULT_CUDA_OPTIONS as TRAIN_DEFAULT_CUDA_OPTIONS,
    SUPPORTED_TYPE_CONFIG_LABELS,
    build_type_config,
)


@dataclass(frozen=True)
class EvalModelPreset:
    key: str
    display_name: str
    model_name_or_path: str
    model_family: str
    model_output_label: str


DEFAULT_ALPHA = TRAIN_DEFAULT_ALPHA
DEFAULT_CUDA_OPTIONS = dict(TRAIN_DEFAULT_CUDA_OPTIONS)
DEFAULT_TYPE_CONFIG_LABELS = SUPPORTED_TYPE_CONFIG_LABELS

MODEL_PRESETS = {
    "tinyllama": EvalModelPreset(
        key="tinyllama",
        display_name="TinyLlama",
        model_name_or_path="TinyLlama/TinyLlama-1.1B-Chat-V0.1",
        model_family="llama",
        model_output_label="llama_small",
    ),
    "llama2_7b": EvalModelPreset(
        key="llama2_7b",
        display_name="Llama2-7B",
        model_name_or_path="meta-llama/Llama-2-7b-hf",
        model_family="llama",
        model_output_label="llama_large",
    ),
    "stablelm_3b": EvalModelPreset(
        key="stablelm_3b",
        display_name="stablelm 3b",
        model_name_or_path="stabilityai/stablelm-zephyr-3b",
        model_family="stablelm",
        model_output_label="stablelm_small",
    ),
    "stablelm2_12b": EvalModelPreset(
        key="stablelm2_12b",
        display_name="stablelm2 12b",
        model_name_or_path="stabilityai/stablelm-2-12b",
        model_family="stablelm",
        model_output_label="stablelm_large",
    ),
}
SUPPORTED_MODEL_PRESET_NAMES = tuple(MODEL_PRESETS.keys())
DEFAULT_MODEL_PRESET_NAMES = SUPPORTED_MODEL_PRESET_NAMES


def _build_model_key(model_name_or_path: str) -> str:
    normalized = model_name_or_path.strip().replace("\\", "/").rstrip("/")
    key = normalized.replace("/", "__")
    key = re.sub(r"[^0-9A-Za-z_]+", "_", key)
    key = re.sub(r"_+", "_", key)
    return key.strip("_").lower() or "custom_model"


def build_direct_model_preset(model_name_or_path: str) -> EvalModelPreset:
    normalized = model_name_or_path.strip()
    return EvalModelPreset(
        key=_build_model_key(normalized),
        display_name=normalized,
        model_name_or_path=normalized,
        model_family="custom",
        model_output_label="custom_model",
    )


def resolve_model_presets(requested_presets: list[str] | None) -> tuple[EvalModelPreset, ...]:
    preset_names = requested_presets or list(DEFAULT_MODEL_PRESET_NAMES)
    resolved_presets: list[EvalModelPreset] = []
    for preset_name in preset_names:
        try:
            resolved_presets.append(MODEL_PRESETS[preset_name])
        except KeyError as exc:
            supported = ", ".join(SUPPORTED_MODEL_PRESET_NAMES)
            raise ValueError(
                f"Unsupported model preset '{preset_name}'. Expected one of: {supported}"
            ) from exc
    return tuple(resolved_presets)


def build_eval_base_dir(outputs_root: Path, eval_name: str, model_output_label: str, alpha: int) -> Path:
    return outputs_root / f"infer_{model_output_label}_{eval_name}_{alpha}"


def build_infer_output_dir(
    outputs_root: Path,
    eval_kind: str,
    model_label: str,
    type_config_label: str,
) -> Path:
    normalized_type_label = build_type_config(type_config_label).label
    return outputs_root / f"infer_{eval_kind}" / f"{model_label}_{normalized_type_label}"


def build_eval_env(
    base_env: dict[str, str],
    model_name_or_path: str,
    output_dir: Path,
    type_config_label: str,
    cuda_visible_devices: str,
    cuda_launch_blocking: str,
    nccl_p2p_disable: str,
) -> dict[str, str]:
    env = base_env.copy()
    env["MODEL_NAME"] = model_name_or_path
    env["DIR_NAME"] = str(output_dir)
    env["PYTORCH_USE_CUDA_DSA"] = "1"
    env["WANDB_DISABLED"] = "True"
    env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    env["CUDA_LAUNCH_BLOCKING"] = cuda_launch_blocking
    env["NCCL_P2P_DISABLE"] = nccl_p2p_disable

    type_config = build_type_config(type_config_label)
    env["MX_EN"] = type_config.mx_en
    env["MA_TYPE"] = type_config.ma_type
    env["MW_TYPE"] = type_config.mw_type
    env["MX_ATTN_EN"] = type_config.mx_attn_en
    env["QKV_TYPE"] = type_config.qkv_type
    env["MX_TYPE"] = type_config.mx_type
    env["MX_SOFT_EN"] = type_config.mx_soft_en
    env["CUSTOM_CUDA"] = type_config.custom_cuda
    env["MX_BITS"] = type_config.mx_bits
    env["MX_ATTN_OUT_EN"] = type_config.mx_attn_out_en
    return env
