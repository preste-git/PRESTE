from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_ALPHA = 1024
DEFAULT_LEARNING_RATES = (1e-4,)
DEFAULT_TYPE_CONFIG_LABELS = ("BF16-BF16",)
DEFAULT_CUDA_OPTIONS = {
    "CUDA_LAUNCH_BLOCKING": "1",
    "NCCL_P2P_DISABLE": "1",
    "CUDA_VISIBLE_DEVICES": "1",
}
DEFAULT_TRAINING_ARGS = {
    "seed": 42,
    "per_device_train_batch_size": 1,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 128,
    "save_steps": 100,
    "save_total_limit": 200,
    "weight_decay": 0.1,
    "warmup_ratio": 0.1,
    "logging_steps": 100,
    "block_size": 1024,
    "rank": 32,
}
EPOCH_PRESETS = {
    "llama": {
        "wikitext": 4.76,
        "alpaca": 1.63,
    },
    "stablelm": {
        "wikitext": 5.53,
        "alpaca": 1.84,
    },
}
DATASET_PRESETS = {
    "wikitext": {
        "dataset_name": "wikitext",
        "dataset_config_name": "wikitext-2-raw-v1",
    },
    "alpaca": {
        "dataset_name": "yahma/alpaca-cleaned",
        "dataset_config_name": None,
    },
}
MODEL_OUTPUT_LABELS = (
    "llama_small",
    "llama_large",
    "stablelm_small",
    "stablelm_large",
)


@dataclass(frozen=True)
class TypeConfig:
    label: str
    mx_en: str
    ma_type: str
    mw_type: str
    mx_attn_en: str
    qkv_type: str
    mx_type: str
    mx_soft_en: str
    custom_cuda: str
    mx_bits: str
    mx_attn_out_en: str


_COMMON_TYPE_FIELDS = {
    "mx_en": "1",
    "mx_attn_en": "1",
    "mx_soft_en": "0",
    "custom_cuda": "True",
    "mx_bits": "32",
    "mx_attn_out_en": "0",
}
_LEFT_MA_TYPES = {
    "BF16": "bfloat16",
    "MXFP8": "fp8_e4m3",
    "PRESTE6": "fp6_b3m2",
    "PRESTE8": "fp8_b3m4",
}
_RIGHT_MW_TYPES = {
    "BF16": "bfloat16",
    "MXFP4": "fp4",
    "MXFP8": "fp8_e4m3",
    "PRESTE6": "fp6_b3m2",
    "PRESTE8": "fp8_b3m4",
}
_QKV_AND_MX_TYPES = {
    "BF16": "bfloat16",
    "MXFP": "fp8_e4m3",
    "PRESTE": "fp8_b3m4",
}
SUPPORTED_TYPE_CONFIG_LABELS = (
    "BF16-BF16",
    "BF16-MXFP4",
    "MXFP8-MXFP8",
    "MXFP8-MXFP4",
    "PRESTE6-PRESTE6",
    "PRESTE6-MXFP4",
    "PRESTE8-PRESTE8",
    "PRESTE8-MXFP4",
)


def _get_left_family(label: str) -> str:
    if label == "BF16":
        return "BF16"
    if label.startswith("MXFP"):
        return "MXFP"
    if label.startswith("PRESTE"):
        return "PRESTE"
    raise ValueError(f"Unsupported left type family '{label}'")


def normalize_type_config_label(label: str) -> str:
    normalized = label.strip().upper().replace("OWL", "PRESTE")
    if normalized not in SUPPORTED_TYPE_CONFIG_LABELS:
        supported = ", ".join(SUPPORTED_TYPE_CONFIG_LABELS)
        raise ValueError(f"Unsupported type config '{label}'. Supported values: {supported}")
    return normalized


def build_type_config(label: str) -> TypeConfig:
    normalized = normalize_type_config_label(label)
    left_label, right_label = normalized.split("-", maxsplit=1)
    left_family = _get_left_family(left_label)
    qkv_and_mx_type = _QKV_AND_MX_TYPES[left_family]
    return TypeConfig(
        label=normalized,
        ma_type=_LEFT_MA_TYPES[left_label],
        mw_type=_RIGHT_MW_TYPES[right_label],
        qkv_type=qkv_and_mx_type,
        mx_type=qkv_and_mx_type,
        **_COMMON_TYPE_FIELDS,
    )


def get_dataset_preset(name: str) -> dict[str, str | None]:
    if name not in DATASET_PRESETS:
        raise ValueError(f"Unsupported dataset preset '{name}'. Expected one of: {', '.join(DATASET_PRESETS)}")
    return DATASET_PRESETS[name]


def get_default_epoch(model_family: str, dataset_preset: str) -> float:
    try:
        return EPOCH_PRESETS[model_family][dataset_preset]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported model_family/dataset_preset combination: {model_family}/{dataset_preset}"
        ) from exc


def infer_model_output_label(model_name_or_path: str, model_family: str) -> str:
    lower_name = model_name_or_path.lower()
    if model_family == "llama":
        if "tinyllama" in lower_name or "1.1b" in lower_name:
            return "llama_small"
        if "llama-2-7b" in lower_name or "llama2-7b" in lower_name or "7b" in lower_name:
            return "llama_large"
    if model_family == "stablelm":
        if "3b" in lower_name:
            return "stablelm_small"
        if "12b" in lower_name:
            return "stablelm_large"
    raise ValueError(
        "Could not infer model output label from model_name_or_path. "
        f"Pass one of: {', '.join(MODEL_OUTPUT_LABELS)}"
    )


def resolve_model_output_label(model_name_or_path: str, model_family: str, requested_label: str) -> str:
    if requested_label == "auto":
        return infer_model_output_label(model_name_or_path, model_family)
    if requested_label not in MODEL_OUTPUT_LABELS:
        raise ValueError(
            f"Unsupported model output label '{requested_label}'. Expected one of: {', '.join(MODEL_OUTPUT_LABELS)}"
        )
    return requested_label


def build_base_dir(outputs_root: Path, model_output_label: str, dataset_preset: str, alpha: int) -> Path:
    return outputs_root / f"train_{model_output_label}_{dataset_preset}_{alpha}"
