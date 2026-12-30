# Execution status

This file is an auditable ledger. No metrics may be inserted here unless produced by actual tool execution.

| Check | Status | Evidence |
|---|---|---|
| CPU unit tests | **31 passed locally** | `PYTHONPATH=src python -m pytest -q` |
| Synthetic smoke dataset pipeline | **passed locally** | 120 toy records; train=96, val=12, test=12; `data/smoke/manifest.json` |
| Dolly download and clean split | Not run (internet/dependencies required) | `data/processed/manifest.json` required |
| LoRA/QLoRA training | Not run (CUDA/dependencies/model weights required) | `training_metrics.json` required |
| Held-out base and adapter model inference | Not run | Both `metrics.json` required |
| Before/after improvement | Not measured | `results/comparison.json` required |
| Training GPU memory/time | Not measured | `training_metrics.json` required |

The default YAML file defines a **proposed configuration**, not the observed hyperparameters of a completed training run.

**Execution constraints:** CUDA training dependencies (`transformers`, `trl`, `peft`, `datasets`, `bitsandbytes`) were not installed; network access to PyPI is blocked in this environment. The 31 tests validate data handling/metrics, not a completed fine-tuning run.
