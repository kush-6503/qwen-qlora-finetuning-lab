# GPU execution and troubleshooting

1. Start a clean Python 3.11 CUDA runtime (Colab T4/L4/A100 or CUDA workstation). Check `!nvidia-smi` on Colab or `nvidia-smi` in shell. Training has **not** been executed by the project authoring environment.
2. Transfer/unzip repository, `cd llm_finetuning_lab`, run `python -m pip install -e '.[train,qlora,report,dev]'`.
3. `python scripts/prepare_data.py --source dolly`. Inspect `data/processed/manifest.json`. Verify license compliance, source category coverage and no group collisions.
4. Start with `python scripts/train.py --config configs/qwen_05b_qlora.yaml`. If OOM, reduce `per_device_train_batch_size: 1`, `max_length: 384`, increase `gradient_accumulation_steps` proportionally.
5. For first smoke run, use a **separate copy** of YAML pointing at `data/smoke/*.jsonl` and `artifacts/smoke`—do not mistake toy output for real model performance.
6. Run base and adapter evaluation with the **same config**, `--max-new-tokens` and test set. See README commands.
7. Run comparison and plot. Save measured artifacts; include actual GPU name and GPU-hours in project report. Evaluate on held-out test only once final decisions are made.
8. Save your run's model commit revision, `pip freeze`, training logs, and config; never upload private tokens, PII or licensed raw data without reviewing terms.

## Common problems

- CUDA unavailable: verify PyTorch CUDA wheel and NVIDIA driver; CPU training is intentionally blocked.
- `bitsandbytes` fails: ensure Linux CUDA-compatible runtime; choose LoRA if 4-bit backend is unsupported.
- `OOM`: use smaller sequence length, smaller micro-batch, gradient checkpointing (already enabled), or smaller model.
- `out of disk`: clean older checkpoints (`save_total_limit=2`) and cached models.
- `KeyError qwen2`: upgrade `transformers`.
- OOM during evaluation: run a separate CPU process or reduce generation length; the default evaluation intentionally uses unquantized inference to compare fairly.
- Data quality: manual inspection is essential; a high lexical score is not guaranteed.

## Responsible budget management

For paid GPUs, set a usage/spend limit and stop the runtime when idle. Estimate training spend as **actual measured GPU-hours × provider hourly price**, add any persistent disk cost. The project deliberately provides no fabricated run time, memory, or dollar results.
