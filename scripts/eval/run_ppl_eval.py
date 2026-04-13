from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _eval_common import (  # noqa: E402
    DEFAULT_CUDA_OPTIONS,
    SUPPORTED_MODEL_PRESET_NAMES,
    SUPPORTED_TYPE_CONFIG_LABELS,
    build_direct_model_preset,
    build_type_config,
    build_eval_env,
    build_infer_output_dir,
    resolve_model_presets,
)
from _ppl_eval_config import (  # noqa: E402
    DEFAULT_ALPHA,
    DEFAULT_DATASET_PRESET,
    DEFAULT_EVAL_ARGS,
    DEFAULT_MODEL_PRESET_NAMES,
    DEFAULT_TYPE_CONFIG_LABELS,
)


SCRIPTS_DIR = SCRIPT_DIR.parent
PRESTE_ROOT = SCRIPTS_DIR.parent
OUTPUTS_ROOT = PRESTE_ROOT / "outputs"
CORE_TRAIN_SCRIPT = (SCRIPTS_DIR / "core" / "train_clm.py").resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run preset-driven PPL evaluation.")
    parser.add_argument(
        "--model-preset",
        dest="model_presets",
        action="append",
        choices=SUPPORTED_MODEL_PRESET_NAMES,
        help="Repeat to evaluate a subset of model presets. Defaults to all inference presets.",
    )
    parser.add_argument(
        "--model-name-or-path",
        help="Evaluate a single Hugging Face repo id or local model path directly. Cannot be combined with --model-preset.",
    )
    parser.add_argument(
        "--type-config",
        dest="type_configs",
        action="append",
        help="Repeat to run multiple type configs. OwL labels are accepted and normalized to PRESTE.",
    )
    parser.add_argument(
        "--alpha", type=int, default=DEFAULT_ALPHA
    )
    parser.add_argument("--cuda-visible-devices", default=DEFAULT_CUDA_OPTIONS["CUDA_VISIBLE_DEVICES"])
    parser.add_argument("--cuda-launch-blocking", default=DEFAULT_CUDA_OPTIONS["CUDA_LAUNCH_BLOCKING"])
    parser.add_argument("--nccl-p2p-disable", default=DEFAULT_CUDA_OPTIONS["NCCL_P2P_DISABLE"])
    parser.add_argument("--list-model-presets", action="store_true", help="Print supported model presets and exit.")
    parser.add_argument("--list-type-configs", action="store_true", help="Print supported type config names and exit.")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def build_command(
    output_dir: Path,
    model_name_or_path: str,
    dataset_preset: dict[str, str | None],
) -> list[str]:
    command = [
        sys.executable,
        str(CORE_TRAIN_SCRIPT),
        "--output_dir",
        str(output_dir),
        "--model_name_or_path",
        model_name_or_path,
        "--seed",
        str(DEFAULT_EVAL_ARGS["seed"]),
        "--dataset_name",
        str(dataset_preset["dataset_name"]),
        "--per_device_train_batch_size",
        str(DEFAULT_EVAL_ARGS["per_device_train_batch_size"]),
        "--per_device_eval_batch_size",
        str(DEFAULT_EVAL_ARGS["per_device_eval_batch_size"]),
        "--gradient_accumulation_steps",
        str(DEFAULT_EVAL_ARGS["gradient_accumulation_steps"]),
        "--save_strategy",
        "steps",
        "--save_steps",
        str(DEFAULT_EVAL_ARGS["save_steps"]),
        "--eval_strategy",
        "steps",
        "--save_total_limit",
        str(DEFAULT_EVAL_ARGS["save_total_limit"]),
        "--weight_decay",
        str(DEFAULT_EVAL_ARGS["weight_decay"]),
        "--warmup_ratio",
        str(DEFAULT_EVAL_ARGS["warmup_ratio"]),
        "--logging_steps",
        str(DEFAULT_EVAL_ARGS["logging_steps"]),
        "--do_eval",
        "--block_size",
        str(DEFAULT_EVAL_ARGS["block_size"]),
        "--overwrite_output_dir",
        "--full_precision",
        "True",
        "--load_best_model_at_end",
        "True",
        "--trust_remote_code",
        "True",
        "--save_model",
        "False",
        "--lora_init",
        "False",
    ]
    dataset_config_name = dataset_preset["dataset_config_name"]
    if dataset_config_name is not None:
        command.extend(["--dataset_config_name", str(dataset_config_name)])
    return command


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_model_presets:
        for preset_name in SUPPORTED_MODEL_PRESET_NAMES:
            print(preset_name)
        return

    if args.list_type_configs:
        for label in SUPPORTED_TYPE_CONFIG_LABELS:
            print(label)
        return

    if args.model_name_or_path and args.model_presets:
        parser.error("--model-name-or-path cannot be combined with --model-preset.")

    if args.model_name_or_path:
        model_presets = (build_direct_model_preset(args.model_name_or_path),)
    else:
        model_presets = resolve_model_presets(args.model_presets or list(DEFAULT_MODEL_PRESET_NAMES))
    type_config_labels = args.type_configs or list(DEFAULT_TYPE_CONFIG_LABELS)

    print("Resolved models:", ", ".join(model_preset.key for model_preset in model_presets))
    print("Resolved type configs:", ", ".join(type_config_labels))

    for model_preset in model_presets:
        print("Model is:", model_preset.display_name)
        print("Model path is:", model_preset.model_name_or_path)

        for type_config_label in type_config_labels:
            resolved_type_config = build_type_config(type_config_label)
            print("Type config is:", resolved_type_config.label)
            print("Current MA is", resolved_type_config.ma_type)
            print("Current MW is", resolved_type_config.mw_type)
            print("Current ATTN TYPE is", resolved_type_config.mx_type)
            print("Current CUSTOM CUDA is", resolved_type_config.custom_cuda)

            output_dir = build_infer_output_dir(
                OUTPUTS_ROOT,
                "ppl",
                model_preset.key,
                resolved_type_config.label,
            )
            output_dir.mkdir(parents=True, exist_ok=True)

            env = build_eval_env(
                os.environ,
                model_preset.model_name_or_path,
                output_dir,
                resolved_type_config.label,
                args.cuda_visible_devices,
                args.cuda_launch_blocking,
                args.nccl_p2p_disable,
            )
            command = build_command(
                output_dir=output_dir,
                model_name_or_path=model_preset.model_name_or_path,
                dataset_preset=DEFAULT_DATASET_PRESET,
            )

            print("Launching:", " ".join(command))
            if args.dry_run:
                continue
            subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
