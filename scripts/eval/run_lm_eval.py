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
from _lm_eval_config import (  # noqa: E402
    DEFAULT_ALPHA,
    DEFAULT_BATCH_SIZE,
    DEFAULT_MODEL_PRESET_NAMES,
    DEFAULT_TASKS,
    DEFAULT_TYPE_CONFIG_LABELS,
    build_model_args,
)


SCRIPTS_DIR = SCRIPT_DIR.parent
PRESTE_ROOT = SCRIPTS_DIR.parent
OUTPUTS_ROOT = PRESTE_ROOT / "outputs"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run preset-driven lm_eval base-model evaluation.")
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
        "--task",
        dest="tasks",
        action="append",
        help="Repeat to run multiple lm_eval tasks.",
    )
    parser.add_argument("--batch-size", default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--alpha", type=int, default=DEFAULT_ALPHA)
    parser.add_argument("--cuda-visible-devices", default=DEFAULT_CUDA_OPTIONS["CUDA_VISIBLE_DEVICES"])
    parser.add_argument("--cuda-launch-blocking", default=DEFAULT_CUDA_OPTIONS["CUDA_LAUNCH_BLOCKING"])
    parser.add_argument("--nccl-p2p-disable", default=DEFAULT_CUDA_OPTIONS["NCCL_P2P_DISABLE"])
    parser.add_argument("--list-model-presets", action="store_true", help="Print supported model presets and exit.")
    parser.add_argument("--list-type-configs", action="store_true", help="Print supported type config names and exit.")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def build_command(
    model_name_or_path: str,
    tasks: list[str],
    output_dir: Path,
    batch_size: str,
) -> list[str]:
    return [
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        build_model_args(model_name_or_path),
        "--batch_size",
        batch_size,
        "--tasks",
        ",".join(tasks),
        "--output_path",
        str(output_dir),
    ]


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
    tasks = args.tasks or list(DEFAULT_TASKS)

    print("Resolved models:", ", ".join(model_preset.key for model_preset in model_presets))
    print("Resolved type configs:", ", ".join(type_config_labels))
    print("Resolved tasks:", ", ".join(tasks))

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
                "lm_eval",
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
                model_name_or_path=model_preset.model_name_or_path,
                tasks=tasks,
                output_dir=output_dir,
                batch_size=args.batch_size,
            )
            print("Launching:", " ".join(command))
            if args.dry_run:
                continue

            task_env = env.copy()
            task_env["TASK_NAME"] = "__".join(tasks)
            subprocess.run(
                command,
                check=True,
                env=task_env,
            )


if __name__ == "__main__":
    main()
