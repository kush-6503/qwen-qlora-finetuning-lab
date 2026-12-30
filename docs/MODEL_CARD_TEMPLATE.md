---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B-Instruct
pipeline_tag: text-generation
---

# Qwen2.5-0.5B-Instruct — Dolly Instruction LoRA/QLoRA Adapter

**Publication status:** NOT TRAINED / NOT VERIFIED. This is a template for a future actual adapter, not an existing release.

## Training data
- Public source: databricks/databricks-dolly-15k (CC BY-SA 3.0). Follow dataset sharing/attribution obligations.
- Dataset cleaned counts: TBD from `manifest.json`.
- Test split held out during model selection: TBD.

## Training
- Method: TBD (LoRA or QLoRA).
- Precision, rank, alpha, dropout, LR, batch, epochs: TBD from actual training config.
- Trainable parameter percentage, CUDA GPU, peak reserved/allocated VRAM, duration: TBD from actual run logs.
- Model revision commit SHA and artifact checksums: TBD.

## Evaluation
- Held-out samples: TBD.
- Baseline exact match / token F1 / ROUGE-L: TBD.
- Adapter exact match / token F1 / ROUGE-L: TBD.
- Paired bootstrap confidence interval: TBD.
- Examples of failures and qualitative review: TBD.

## Usage example

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
base = AutoModelForCausalLM.from_pretrained(model_id)
model = PeftModel.from_pretrained(base, "path/to/adapter")
model.eval()
```

## Risks and limitations
Generated responses can contain incorrect, biased, or unsafe content. The dataset covers specific instruction styles; training does not establish general intelligence, factual reliability or real-world safety. Do not use for high-stakes decisions without validation. Dolly answer phrasing is non-unique and lexical metrics are imperfect.
