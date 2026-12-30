# Experiment design and ablation plan

**Question:** Does LoRA or 4-bit QLoRA adaptation improve Qwen2.5-0.5B-Instruct instruction response quality on held-out Dolly categories, and at what training efficiency cost?

1. **Baseline:** frozen original Qwen instruct checkpoint evaluated on held-out test.
2. **Main QLoRA:** rank 16, alpha 32, dropout .05, NF4 + nested quant, 2 epochs, learning rate 2e-4, max 512 tokens.
3. **LoRA control:** same training parameters; unquantized base with BF16/FP16 compute. Only change precision/memory profile.
4. **Rank ablation:** ranks 8 and 32 with otherwise fixed settings. Measure trainable params and peak memory. Run multiple random seeds if budget permits.
5. **Data-size ablation:** train on 25%, 50%, 100% training records only, **never** test records; evaluate validation first.
6. **Learning-rate ablation:** 1e-4 and 3e-4; select on validation only.
7. **Final held-out comparison:** exact match, token F1, ROUGE-L F1, category scores, paired bootstrap CIs. Sample 50-100 qualitative cases to inspect instruction adherence, factual failures, format errors and refusals.
8. **Efficiency:** elapsed training seconds, peak allocated/reserved VRAM GiB, trainable percentage, generation per-item latency and total GPU-hour cost.

**Caveats:** Dolly responses are not uniquely correct. Exact match penalizes paraphrases; ROUGE/Token-F1 do not prove truth. An independent task-specific benchmark and blinded human grading would strengthen a resume claim. The test set must remain unexamined until configuration selection is frozen.

## Results table (fill only with measured runs)

| Experiment | Val loss | Held-out token F1 | ROUGE-L F1 | Train time (min) | VRAM peak (GiB) | Trainable params (%) |
|---|---:|---:|---:|---:|---:|---:|
| Base | TBD | TBD | TBD | n/a | n/a | 0 |
| LoRA r16 | TBD | TBD | TBD | TBD | TBD | TBD |
| QLoRA NF4 r16 | TBD | TBD | TBD | TBD | TBD | TBD |
