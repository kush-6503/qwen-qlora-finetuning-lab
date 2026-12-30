# Qwen Instruction Fine-Tuning Lab — LoRA vs QLoRA

**Status:** reproducible experiment implementation; **GPU fine-tuning and model-quality gains are NOT yet measured**. The included CI runs code-level and dataset smoke tests, not CUDA training. Never claim a training run, GPU memory number, or accuracy improvement until `training_metrics.json` and both `metrics.json` artifacts exist from a real run.

## Project specification

| Component | Implementation |
|---|---|
| Base model | [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), **0.49B** parameters, Apache-2.0. Optional 1.5B configuration. |
| Dataset | [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k), **15,011** instruction/response records, eight task categories, CC BY-SA 3.0. Final counts and hashes are saved when downloaded/cleaned. |
| Task | Supervised instruction-following, multiple categories (classification, summarization, QA, generation, extraction, etc.). |
| Training | LoRA BF16/FP16, QLoRA 4-bit NF4 with double quantization; rank 16, alpha 32, dropout 0.05; standard attention/MLP projection targets. |
| Optimization | 2 epochs, learning rate `2e-4`, micro-batch 2, gradient accumulation 8, effective batch 16 examples/device, max length 512; gradient checkpointing. |
| Evaluation | Baseline vs adapter on **same held-out test inputs** with greedy decoding, token-F1, ROUGE-L F1, exact match, category breakdown, paired bootstrap intervals. |
| Efficiency | Measured CUDA peak allocated/reserved GiB, training duration, model trainable parameter percentage, generation latency; saved to JSON. |
| Reproducibility | Seeded stratified-by-category split, duplicate-input removal, SHA-256 split hashes, pinned model id/revision field, config checksums, dependency versions, CUDA device logs. |

> **Do not confuse lexical overlap metrics with general factuality.** Dolly has open-ended answers; Token-F1 and ROUGE-L undercount legitimate paraphrases. Use qualitative review and a separate objective benchmark if making general-performance claims.

## A. Local CPU checks (no large downloads)

```bash
python -m venv .venv
source .venv/bin/activate           # Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/make_smoke_dataset.py --count 120
python scripts/prepare_data.py --source jsonl --input data/sample/toy_instructions.jsonl --output data/smoke
```

The **synthetic toy records are only for verifying the split and file pipeline**. They are not fine-tuning results.

## B. Real GPU fine-tuning (CUDA and internet required)

Use an NVIDIA CUDA GPU with enough free VRAM (12-16 GiB is a *starting suggestion*, not a measured minimum). Test your actual GPU capacity and reduce batch size/max_length if OOM. A Colab GPU or an owned GPU cloud VM works. Do not commit access tokens or model weights.

```bash
python -m pip install -e '.[train,qlora,report,dev]'
python scripts/prepare_data.py --source dolly
# Inspect data/processed/manifest.json and split sizes before training.
python scripts/train.py --config configs/qwen_05b_qlora.yaml
# Optional separate full-precision adapter experiment:
python scripts/train.py --config configs/qwen_05b_lora.yaml
```

The GPU run saves `artifacts/qwen05b-qlora/adapter/`, `training_metrics.json`, `log_history.json`. Training includes an untouched validation split; the test split must not be used for model selection.

## C. Same-condition held-out baseline vs trained adapter

```bash
python scripts/evaluate.py --config configs/qwen_05b_qlora.yaml --checkpoint base --output results/base
python scripts/evaluate.py --config configs/qwen_05b_qlora.yaml --checkpoint adapter --output results/adapter
python scripts/compare.py --base results/base --adapter results/adapter --output results/comparison.json
python scripts/plot_results.py --comparison results/comparison.json
streamlit run scripts/dashboard.py
```

`evaluate.py` loads the **unquantized** model for both arms to avoid confounding evaluation precision; adapter weights are attached to that same base. Evaluation may be CPU-slow but can run without a CUDA GPU for the small default model if RAM suffices. Use `--limit 3` *only* for smoke runs; `compare.py` refuses to treat smoke-only outputs as final results. The comparison also rejects mismatched test hashes or decoding settings.

## D. Required research evidence before claiming success

- `data/processed/manifest.json`: actual dataset size after validation and dedup, categories, split counts, hashes.
- `artifacts/*/training_metrics.json`: measured duration, peak CUDA VRAM, model params, LoRA trainable percentage, train/eval losses and library versions.
- `results/base/metrics.json` and `results/adapter/metrics.json`: actual held-out metrics and latencies.
- `results/*/predictions.jsonl`: per-sample prediction/ref, error analysis.
- `results/comparison.json` and plot: measured paired delta and 95% bootstrap CI.
- CI green check for CPU tests. Optional tracking via screenshots of training curves/`nvidia-smi` (no secrets).

**Never invent an improvement.** If QLoRA does not beat baseline, report that finding and investigate task balance, learning rates, prompt templates, and evaluation validity.

## Limitations and integrity checks

- QLoRA requires CUDA/bitsandbytes; 4-bit is not portable to CPU-only runners. Training downloads model and dataset; internet and acceptance of license terms are required.
- `model_revision: main` is convenient but **not immutable**. For strict reproduction, replace with the specific model repository commit SHA used in your training and log it.
- Instruction deduplication groups normalized instruction+context; it is not semantic or answer-text leakage detection.
- The default LoRA and QLoRA configs can be compared, but their hardware performance should be compared **on the same GPU, same software environment, and identical data**.
- The full dataset's reported row count is from its public description; actual split counts must come from your run manifest.
- If a dependency API changes, adapt scripts to that version and re-run; version ranges permit compatible updates rather than guaranteeing every future release.

## File map

```text
configs/             model, optimizer, LoRA/QLoRA hyperparameters
scripts/prepare_data.py    Dolly download, validation, split manifest
scripts/train.py           actual PEFT SFTTrainer training, GPU stats
scripts/evaluate.py        base/adapted model generations
scripts/compare.py         paired evaluation + 95% confidence intervals
scripts/plot_results.py    measured metrics plot
scripts/dashboard.py       interactive results reader
scripts/make_smoke_dataset.py    synthetic file-format check only
src/finetune_lab/core.py   tested dataset + metrics functions
tests/                     CPU unit tests
.github/workflows/         CI for CPU tests & dataset smoke
docs/                      GPU runbook, experiment design, report template
```

## Verified public technical references

- [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [Dolly dataset card and license](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
- [TRL SFTTrainer documentation](https://huggingface.co/docs/trl/sft_trainer)
- [TRL + PEFT and QLoRA configuration](https://huggingface.co/docs/trl/peft_integration)

## Extra demonstrations

- **Colab notebook:** `Colab_QLoRA_End_to_End.ipynb` executes the full GPU training + held-out evaluation flow (requires a Colab GPU session and package/model downloads).
- **Interactive chat:** `python scripts/chat.py --prompt "Explain gradient accumulation"` compares with `--adapter artifacts/qwen05b-qlora/adapter` after training.
- **Adapter publication:** fill `docs/MODEL_CARD_TEMPLATE.md` with **measured** results before sharing any adapter.
