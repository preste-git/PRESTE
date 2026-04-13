import argparse
import os
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _finetune_config import (  # noqa: E402
    DEFAULT_ALPHA,
    DEFAULT_CUDA_OPTIONS,
    DEFAULT_LEARNING_RATES,
    DEFAULT_TRAINING_ARGS,
    DEFAULT_TYPE_CONFIG_LABELS,
    MODEL_OUTPUT_LABELS,
    build_base_dir,
    build_type_config,
    get_dataset_preset,
    get_default_epoch,
    resolve_model_output_label,
    SUPPORTED_TYPE_CONFIG_LABELS,
)


SCRIPTS_DIR = SCRIPT_DIR.parent
PRESTE_ROOT = SCRIPTS_DIR.parent
OUTPUTS_ROOT = PRESTE_ROOT / "outputs"
CORE_TRAIN_SCRIPT = (SCRIPTS_DIR / "core" / "lora_train_clm.py").resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run preset-driven LoRA finetuning.")
    parser.add_argument("--model-name-or-path", required=False, help="Base model path or hub id.")
    parser.add_argument("--model-family", choices=("llama", "stablelm"), required=False)
    parser.add_argument("--dataset-preset", choices=("wikitext", "alpaca"), required=False)
    parser.add_argument(
        "--type-config",
        dest="type_configs",
        action="append",
        help="Repeat to run multiple type configs. OwL labels are accepted and normalized to PRESTE.",
    )
    parser.add_argument(
        "--learning-rate",
        dest="learning_rates",
        action="append",
        type=float,
        help="Repeat to run multiple learning rates.",
    )
    parser.add_argument("--num-train-epochs", type=float, required=False, default=None)
    parser.add_argument(
        "--model-output-label",
        default="auto",
        choices=("auto",) + MODEL_OUTPUT_LABELS,
        help="Path label used in output directories. Defaults to auto-infer from the model path.",
    )
    parser.add_argument("--alpha", type=int, default=DEFAULT_ALPHA)
    parser.add_argument("--rank", type=int, default=DEFAULT_TRAINING_ARGS["rank"])
    parser.add_argument("--cuda-visible-devices", default=DEFAULT_CUDA_OPTIONS["CUDA_VISIBLE_DEVICES"])
    parser.add_argument("--cuda-launch-blocking", default=DEFAULT_CUDA_OPTIONS["CUDA_LAUNCH_BLOCKING"])
    parser.add_argument("--nccl-p2p-disable", default=DEFAULT_CUDA_OPTIONS["NCCL_P2P_DISABLE"])
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        default=None,
        help="Resume a single run from a specific Trainer checkpoint directory.",
    )
    parser.add_argument(
        "--resume-from-latest-checkpoint",
        action="store_true",
        help="For each resolved output directory, resume from the highest checkpoint-N directory.",
    )
    parser.add_argument("--list-type-configs", action="store_true", help="Print supported type config names and exit.")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def get_checkpoint_step(checkpoint_dir: Path) -> int | None:
    prefix = "checkpoint-"
    if not checkpoint_dir.is_dir() or not checkpoint_dir.name.startswith(prefix):
        return None
    suffix = checkpoint_dir.name[len(prefix):]
    if not suffix.isdigit():
        return None
    return int(suffix)


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    if not output_dir.is_dir():
        return None

    checkpoints = []
    for child in output_dir.iterdir():
        step = get_checkpoint_step(child)
        if step is not None:
            checkpoints.append((step, child))

    if not checkpoints:
        return None
    return max(checkpoints, key=lambda item: item[0])[1]


def validate_resume_checkpoint(checkpoint_dir: Path) -> None:
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {checkpoint_dir}")

    missing = [
        name
        for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt")
        if not (checkpoint_dir / name).is_file()
    ]
    if not (checkpoint_dir / "adapter_model.safetensors").is_file() and not (
        checkpoint_dir / "adapter_model.bin"
    ).is_file():
        missing.append("adapter_model.safetensors or adapter_model.bin")
    if missing:
        raise FileNotFoundError(
            f"Resume checkpoint {checkpoint_dir} is missing files needed to continue training state: "
            + ", ".join(missing)
        )


def build_command(
    output_dir: Path,
    model_name_or_path: str,
    dataset_preset: dict[str, str | None],
    learning_rate: float,
    num_train_epochs: float,
    alpha: int,
    rank: int,
    resume_from_checkpoint: Path | None,
) -> list[str]:
    command = [
        sys.executable,
        str(CORE_TRAIN_SCRIPT),
        "--output_dir",
        str(output_dir),
        "--model_name_or_path",
        model_name_or_path,
        "--learning_rate",
        str(learning_rate),
        "--seed",
        str(DEFAULT_TRAINING_ARGS["seed"]),
        "--dataset_name",
        str(dataset_preset["dataset_name"]),
        "--num_train_epochs",
        str(num_train_epochs),
        "--per_device_train_batch_size",
        str(DEFAULT_TRAINING_ARGS["per_device_train_batch_size"]),
        "--per_device_eval_batch_size",
        str(DEFAULT_TRAINING_ARGS["per_device_eval_batch_size"]),
        "--gradient_accumulation_steps",
        str(DEFAULT_TRAINING_ARGS["gradient_accumulation_steps"]),
        "--save_strategy",
        "steps",
        "--save_steps",
        str(DEFAULT_TRAINING_ARGS["save_steps"]),
        "--eval_strategy",
        "steps",
        "--save_total_limit",
        str(DEFAULT_TRAINING_ARGS["save_total_limit"]),
        "--weight_decay",
        str(DEFAULT_TRAINING_ARGS["weight_decay"]),
        "--warmup_ratio",
        str(DEFAULT_TRAINING_ARGS["warmup_ratio"]),
        "--logging_steps",
        str(DEFAULT_TRAINING_ARGS["logging_steps"]),
        "--do_train",
        "--do_eval",
        "--block_size",
        str(DEFAULT_TRAINING_ARGS["block_size"]),
        "--overwrite_output_dir",
        "--full_precision",
        "True",
        "--load_best_model_at_end",
        "True",
        "--trust_remote_code",
        "True",
        "--save_model",
        "True",
        "--lora_alpha",
        str(alpha),
        "--lora_init",
        "True",
        "--rank",
        str(rank),
    ]
    dataset_config_name = dataset_preset["dataset_config_name"]
    if dataset_config_name is not None:
        command.extend(["--dataset_config_name", str(dataset_config_name)])
    if resume_from_checkpoint is not None:
        command.extend(["--resume_from_checkpoint", str(resume_from_checkpoint)])
    return command


def build_env(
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


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_type_configs:
        for label in SUPPORTED_TYPE_CONFIG_LABELS:
            print(label)
        return

    if args.resume_from_checkpoint is not None and args.resume_from_latest_checkpoint:
        parser.error("Use only one of --resume-from-checkpoint or --resume-from-latest-checkpoint.")

    for required_arg in ("model_name_or_path", "model_family", "dataset_preset"):
        if getattr(args, required_arg) in (None, ""):
            parser.error(f"--{required_arg.replace('_', '-')} is required unless --list-type-configs is used.")

    dataset_preset = get_dataset_preset(args.dataset_preset)
    type_config_labels = args.type_configs or list(DEFAULT_TYPE_CONFIG_LABELS)
    learning_rates = args.learning_rates or list(DEFAULT_LEARNING_RATES)
    num_train_epochs = args.num_train_epochs
    if num_train_epochs is None:
        num_train_epochs = get_default_epoch(args.model_family, args.dataset_preset)
    model_output_label = resolve_model_output_label(
        args.model_name_or_path,
        args.model_family,
        args.model_output_label,
    )

    if args.resume_from_checkpoint is not None and (len(type_config_labels) != 1 or len(learning_rates) != 1):
        parser.error(
            "--resume-from-checkpoint resumes one concrete run. "
            "Use exactly one --type-config and one --learning-rate, or use --resume-from-latest-checkpoint."
        )

    base_dir = build_base_dir(
        OUTPUTS_ROOT,
        model_output_label,
        args.dataset_preset,
        args.alpha,
    )

    print("Resolved model_output_label:", model_output_label)
    print("Resolved num_train_epochs:", num_train_epochs)
    print("Resolved type_configs:", ", ".join(type_config_labels))
    if args.resume_from_checkpoint is not None or args.resume_from_latest_checkpoint:
        print("Resume mode: --num-train-epochs is the total target epochs, not additional epochs.")

    for type_config_label in type_config_labels:
        resolved_type_config = build_type_config(type_config_label)
        print("Model is:", model_output_label)
        print("Type config is:", resolved_type_config.label)
        print("Current MA is", resolved_type_config.ma_type)
        print("Current MW is", resolved_type_config.mw_type)
        print("Current ATTN TYPE is", resolved_type_config.mx_type)
        print("Current CUSTOM CUDA is", resolved_type_config.custom_cuda)

        for learning_rate in learning_rates:
            target_dir = (
                Path(resolved_type_config.label)
                / f"training_{learning_rate}"
            )
            output_dir = base_dir / "output" / target_dir / model_output_label
            output_dir.mkdir(parents=True, exist_ok=True)

            resume_from_checkpoint = None
            if args.resume_from_checkpoint is not None:
                resume_from_checkpoint = args.resume_from_checkpoint.expanduser().resolve()
            elif args.resume_from_latest_checkpoint:
                resume_from_checkpoint = find_latest_checkpoint(output_dir)
                if resume_from_checkpoint is None:
                    raise FileNotFoundError(f"No checkpoint-* directories found under {output_dir}")

            if resume_from_checkpoint is not None:
                validate_resume_checkpoint(resume_from_checkpoint)
                print("Resuming from checkpoint:", resume_from_checkpoint)

            env = build_env(
                os.environ,
                args.model_name_or_path,
                output_dir,
                resolved_type_config.label,
                args.cuda_visible_devices,
                args.cuda_launch_blocking,
                args.nccl_p2p_disable,
            )
            command = build_command(
                output_dir=output_dir,
                model_name_or_path=args.model_name_or_path,
                dataset_preset=dataset_preset,
                learning_rate=learning_rate,
                num_train_epochs=num_train_epochs,
                alpha=args.alpha,
                rank=args.rank,
                resume_from_checkpoint=resume_from_checkpoint,
            )

            print("Launching:", " ".join(command))
            if args.dry_run:
                continue
            subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
