# PRESTE

PRESTE is an experiment repository for quantized inference, LoRA fine-tuning,
and post-training evaluation.

## Setup

The setup scripts create and populate a conda environment named `preste` by
default. They intentionally refuse to operate on an environment named `qlora`.

```bash
# Create the conda environment and clone third-party sources.
CLONE_SOURCES=1 bash setup/01_create_preste_env.sh

conda activate preste

# Install PyTorch, bitsandbytes, datasets, evaluate, lm_eval, and editable
# third-party packages from third_party/src.
bash setup/02_install_python_packages.sh

# Link PRESTE runtime patches into the editable transformers/peft/accelerate
# source trees.
bash setup/03_link_runtime_patches.sh

# This currently prints hook guidance only; runtime environment variables are
# not written automatically.
bash setup/04_write_activate_hooks.sh
```

If the third-party repositories already exist under `third_party/src`, run
`setup/01_create_preste_env.sh` without `CLONE_SOURCES=1`.

## Target Models

This repository targets four model families through the eval presets:

| Preset | Model |
| --- | --- |
| `tinyllama` | `TinyLlama/TinyLlama-1.1B-Chat-V0.1` |
| `stablelm_3b` | `stabilityai/stablelm-zephyr-3b` |
| `llama2_7b` | `meta-llama/Llama-2-7b-hf` |
| `stablelm2_12b` | `stabilityai/stablelm-2-12b` |

PPL is measured through the Hugging Face `evaluate`/Trainer evaluation flow,
and CSQA is measured through `lm_eval` with the `commonsense_qa` task.

Supported type configs include:

```text
BF16-BF16
BF16-MXFP4
MXFP8-MXFP8
MXFP8-MXFP4
PRESTE6-PRESTE6
PRESTE6-MXFP4
PRESTE8-PRESTE8
PRESTE8-MXFP4
```

## Inference Evaluation

Use `scripts/eval/run_ppl_eval.py` to measure inference PPL on wikitext:

```bash
python scripts/eval/run_ppl_eval.py \
  --model-preset stablelm_3b \
  --type-config BF16-BF16
```

Use `scripts/eval/run_lm_eval.py` to measure inference CSQA with `lm_eval`:

```bash
python scripts/eval/run_lm_eval.py \
  --model-preset stablelm_3b \
  --type-config PRESTE6-PRESTE6 \
  --task commonsense_qa \
  --batch-size auto:1
```

To check available presets without launching evaluation:

```bash
python scripts/eval/run_ppl_eval.py --list-model-presets
python scripts/eval/run_lm_eval.py --list-type-configs
```

## Fine-Tuning

Use `scripts/train/run_finetune.py` for LoRA fine-tuning. Wikitext and alpaca
are available through `--dataset-preset`.

TinyLlama wikitext example:

```bash
python scripts/train/run_finetune.py \
  --model-name-or-path stabilityai/stablelm-zephyr-3b \
  --model-family llama \
  --dataset-preset wikitext \
  --type-config BF16-BF16 \
  --learning-rate 0.0001 \
  --model-output-label llama_small
```

StableLM 3B alpaca example:

```bash
python scripts/train/run_finetune.py \
  --model-name-or-path stabilityai/stablelm-zephyr-3b \
  --model-family stablelm \
  --dataset-preset alpaca \
  --type-config PRESTE6-PRESTE6 \
  --learning-rate 0.0001 \
  --model-output-label stablelm_small
```

Fine-tuning outputs are written under:

```text
outputs/train_<model_output_label>_<dataset_preset>_<alpha>/output/<TYPE>/training_<lr>/<model_output_label>/
```

For a wikitext fine-tuned LoRA adapter, use
`scripts/eval/run_ppl_eval_lora.py` to measure the final PPL. This wrapper is
currently file-configured rather than argparse-based: set `MODEL_NAME_ARRAY`,
`ADAPTER_NAME`, and the matching type/base output path near the top of the file,
then run:

```bash
python scripts/eval/run_ppl_eval_lora.py
```

For an alpaca fine-tuned LoRA adapter, use
`scripts/eval/run_lm_eval_lora.py` to measure CSQA:

```bash
python scripts/eval/run_lm_eval_lora.py \
  --train-run train_llama_small_alpaca_1024 \
  --type-config PRESTE6-PRESTE6 \
  --learning-rate 0.0001 \
  --model-output-label llama_small \
  --checkpoint latest \
  --task commonsense_qa \
  --batch-size auto:1
```

`--train-run` is the directory name under `outputs/`. For example, the default
TinyLlama alpaca run with `--alpha 1024` uses `train_llama_small_alpaca_1024`.
