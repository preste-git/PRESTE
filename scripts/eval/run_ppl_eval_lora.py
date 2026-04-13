from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _eval_common import (  # noqa: E402
    DEFAULT_CUDA_OPTIONS,
    SUPPORTED_TYPE_CONFIG_LABELS,
    build_eval_env,
    build_type_config,
)
from _ppl_eval_config import (  # noqa: E402
    DEFAULT_DATASET_PRESET,
    DEFAULT_EVAL_ARGS,
)


SCRIPTS_DIR = SCRIPT_DIR.parent
PRESTE_ROOT = SCRIPTS_DIR.parent
OUTPUTS_ROOT = PRESTE_ROOT / "outputs"
CORE_TRAIN_SCRIPT = (SCRIPTS_DIR / "core" / "lora_train_clm.py").resolve()

DEFAULT_TRAIN_RUN = "train_llama_small_wikitext_16"
DEFAULT_LORA_TYPE_CONFIG_LABELS = ("MXFP8-MXFP8", "PRESTE6-PRESTE6")
DEFAULT_LEARNING_RATE = "0.0001"
DEFAULT_MODEL_OUTPUT_LABEL = "llama_small"
CHECKPOINT_PREFIX = "checkpoint-"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run PPL evaluation against LoRA adapter checkpoints from a training output tree."
    )
    parser.add_argument(
        "--train-run",
        default=DEFAULT_TRAIN_RUN,
        help="Training run directory name under outputs/.",
    )
    parser.add_argument(
        "--type-config",
        dest="type_configs",
        action="append",
        help="Repeat to evaluate multiple type configs. Defaults to the completed LoRA configs only.",
    )
    parser.add_argument(
        "--learning-rate",
        default=DEFAULT_LEARNING_RATE,
        help="Training learning-rate path suffix without the training_ prefix.",
    )
    parser.add_argument(
        "--model-output-label",
        default=DEFAULT_MODEL_OUTPUT_LABEL,
        help="Model output label used inside the training output tree.",
    )
    parser.add_argument(
        "--checkpoint",
        default="latest",
        help="Checkpoint name or step number. Use 'latest' to pick the largest checkpoint-* directory.",
    )
    parser.add_argument("--cuda-visible-devices", default=DEFAULT_CUDA_OPTIONS["CUDA_VISIBLE_DEVICES"])
    parser.add_argument("--cuda-launch-blocking", default=DEFAULT_CUDA_OPTIONS["CUDA_LAUNCH_BLOCKING"])
    parser.add_argument("--nccl-p2p-disable", default=DEFAULT_CUDA_OPTIONS["NCCL_P2P_DISABLE"])
    parser.add_argument("--list-type-configs", action="store_true", help="Print supported type config names and exit.")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def build_adapter_root(
    train_run: str,
    type_config_label: str,
    learning_rate: str,
    model_output_label: str,
) -> Path:
    normalized_type_label = build_type_config(type_config_label).label
    return (
        OUTPUTS_ROOT
        / train_run
        / "output"
        / normalized_type_label
        / f"training_{learning_rate}"
        / model_output_label
    )


def _checkpoint_sort_key(path: Path) -> int:
    match = re.fullmatch(rf"{CHECKPOINT_PREFIX}(\d+)", path.name)
    if match is None:
        raise ValueError(f"Unexpected checkpoint directory name '{path.name}'")
    return int(match.group(1))


def resolve_checkpoint_dir(adapter_root: Path, checkpoint: str) -> Path:
    if not adapter_root.is_dir():
        raise FileNotFoundError(f"Adapter root does not exist: {adapter_root}")

    if checkpoint == "latest":
        candidates = [
            path
            for path in adapter_root.iterdir()
            if path.is_dir() and re.fullmatch(rf"{CHECKPOINT_PREFIX}\d+", path.name)
        ]
        if not candidates:
            raise FileNotFoundError(f"No checkpoint-* directories found under {adapter_root}")
        return max(candidates, key=_checkpoint_sort_key)

    checkpoint_name = checkpoint if checkpoint.startswith(CHECKPOINT_PREFIX) else f"{CHECKPOINT_PREFIX}{checkpoint}"
    checkpoint_dir = adapter_root / checkpoint_name
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Requested checkpoint does not exist: {checkpoint_dir}")
    return checkpoint_dir


def read_base_model_name_or_path(adapter_dir: Path) -> str:
    adapter_config_path = adapter_dir / "adapter_config.json"
    if not adapter_config_path.is_file():
        raise FileNotFoundError(f"Missing adapter config: {adapter_config_path}")

    with adapter_config_path.open("r", encoding="utf-8") as handle:
        adapter_config = json.load(handle)

    base_model_name_or_path = adapter_config.get("base_model_name_or_path")
    if not base_model_name_or_path:
        raise ValueError(f"`base_model_name_or_path` is missing from {adapter_config_path}")
    return str(base_model_name_or_path)


def build_eval_output_dir(
    train_run: str,
    type_config_label: str,
    learning_rate: str,
    checkpoint_name: str,
) -> Path:
    normalized_type_label = build_type_config(type_config_label).label
    return (
        OUTPUTS_ROOT
        / "infer_ppl"
        / train_run
        / normalized_type_label
        / f"training_{learning_rate}"
        / checkpoint_name
    )


def build_command(
    output_dir: Path,
    model_name_or_path: str,
    adapter_dir: Path,
    dataset_preset: dict[str, str | None],
) -> list[str]:
    command = [
        sys.executable,
        str(CORE_TRAIN_SCRIPT),
        "--output_dir",
        str(output_dir),
        "--model_name_or_path",
        model_name_or_path,
        "--adapter_name_or_path",
        str(adapter_dir),
        "--seed",
        str(DEFAULT_EVAL_ARGS["seed"]),
        "--dataset_name",
        str(dataset_preset["dataset_name"]),
        "--per_device_eval_batch_size",
        str(DEFAULT_EVAL_ARGS["per_device_eval_batch_size"]),
        "--do_eval",
        "--block_size",
        str(DEFAULT_EVAL_ARGS["block_size"]),
        "--overwrite_output_dir",
        "--full_precision",
        "True",
        "--trust_remote_code",
        "True",
    ]
    dataset_config_name = dataset_preset["dataset_config_name"]
    if dataset_config_name is not None:
        command.extend(["--dataset_config_name", str(dataset_config_name)])
    return command


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_type_configs:
        for label in SUPPORTED_TYPE_CONFIG_LABELS:
            print(label)
        return

    type_config_labels = args.type_configs or list(DEFAULT_LORA_TYPE_CONFIG_LABELS)

    print("Training run:", args.train_run)
    print("Resolved type configs:", ", ".join(type_config_labels))
    print("Learning rate:", args.learning_rate)
    print("Checkpoint selector:", args.checkpoint)
    print("Dataset:", DEFAULT_DATASET_PRESET["dataset_name"])

    for type_config_label in type_config_labels:
        resolved_type_config = build_type_config(type_config_label)
        adapter_root = build_adapter_root(
            train_run=args.train_run,
            type_config_label=resolved_type_config.label,
            learning_rate=args.learning_rate,
            model_output_label=args.model_output_label,
        )
        checkpoint_dir = resolve_checkpoint_dir(adapter_root, args.checkpoint)
        base_model_name_or_path = read_base_model_name_or_path(checkpoint_dir)
        output_dir = build_eval_output_dir(
            train_run=args.train_run,
            type_config_label=resolved_type_config.label,
            learning_rate=args.learning_rate,
            checkpoint_name=checkpoint_dir.name,
        )

        print("Type config is:", resolved_type_config.label)
        print("Adapter root is:", adapter_root)
        print("Selected checkpoint is:", checkpoint_dir)
        print("Base model is:", base_model_name_or_path)
        print("Current MA is", resolved_type_config.ma_type)
        print("Current MW is", resolved_type_config.mw_type)
        print("Current ATTN TYPE is", resolved_type_config.mx_type)
        print("Current CUSTOM CUDA is", resolved_type_config.custom_cuda)

        output_dir.mkdir(parents=True, exist_ok=True)

        env = build_eval_env(
            os.environ,
            base_model_name_or_path,
            output_dir,
            resolved_type_config.label,
            args.cuda_visible_devices,
            args.cuda_launch_blocking,
            args.nccl_p2p_disable,
        )
        command = build_command(
            output_dir=output_dir,
            model_name_or_path=base_model_name_or_path,
            adapter_dir=checkpoint_dir,
            dataset_preset=DEFAULT_DATASET_PRESET,
        )
        print("Launching:", " ".join(command))
        if args.dry_run:
            continue

        task_env = env.copy()
        task_env["TASK_NAME"] = "ppl_wikitext"
        task_env["ADAPTER_NAME_OR_PATH"] = str(checkpoint_dir)
        subprocess.run(
            command,
            check=True,
            env=task_env,
        )


if __name__ == "__main__":
    main()
