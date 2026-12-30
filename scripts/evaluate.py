#!/usr/bin/env python3
"""Generate on exactly the same test prompts with base or adapter, save raw outputs."""
import argparse
import json
import time
from pathlib import Path

import yaml
from finetune_lab.core import read_jsonl, user_prompt, evaluate_pairs, hash_file, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/qwen_05b_qlora.yaml")
    parser.add_argument("--checkpoint", choices=["base", "adapter"], required=True)
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=0, help="Smoke only; never compare smoke with full test")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    cli = parser.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    c = yaml.safe_load(Path(cli.config).read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(c["model_id"], revision=c.get("model_revision", "main"))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        device = "cuda"
    else:
        dtype = torch.float32
        device = "cpu"
    # Evaluation intentionally uses the same non-quantized base for both arms
    # so quantization does not introduce a confounding inference difference.
    model = AutoModelForCausalLM.from_pretrained(c["model_id"], torch_dtype=dtype,
                         revision=c.get("model_revision", "main"))
    if cli.checkpoint == "adapter":
        from peft import PeftModel
        adapter = cli.adapter_path or str(Path(c["output_dir"]) / "adapter")
        if not Path(adapter).exists():
            raise FileNotFoundError(f"Adapter missing: {adapter}")
        model = PeftModel.from_pretrained(model, adapter)
    model.to(device)
    model.eval()
    rows = list(read_jsonl(c["test_file"]))
    if cli.limit:
        rows = rows[:cli.limit]
    if not rows:
        raise ValueError("Empty test set")
    predictions = []
    for i, row in enumerate(rows, 1):
        messages = [{"role": "system", "content": "You are a helpful, accurate assistant."},
                    {"role": "user", "content": user_prompt(row)}]
        chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(chat, return_tensors="pt", truncation=True,
                            max_length=int(c["max_length"])).to(device)
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**encoded, do_sample=False,
                                    max_new_tokens=cli.max_new_tokens,
                                    pad_token_id=tokenizer.eos_token_id)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        generated = output[0][encoded["input_ids"].shape[1]:]
        answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
        predictions.append({"id": row["id"], "category": row["category"],
                            "reference": row["response"], "prediction": answer,
                            "latency_seconds": elapsed, "output_tokens": int(generated.shape[0])})
        if i % 25 == 0 or i == len(rows):
            print(f"{cli.checkpoint}: {i}/{len(rows)}", flush=True)
    summary = evaluate_pairs(predictions)
    latencies = sorted(p["latency_seconds"] for p in predictions)
    summary.update({"model": c["model_id"], "checkpoint": cli.checkpoint,
                    "quantized_for_evaluation": False,
                    "generation": {"do_sample": False, "max_new_tokens": cli.max_new_tokens},
                    "test_sha256": hash_file(c["test_file"]),
                    "mean_latency_seconds_per_example": sum(latencies) / len(latencies),
                    "p95_latency_seconds": latencies[min(len(latencies)-1, int(0.95*len(latencies)))],
                    "total_generated_tokens": sum(p["output_tokens"] for p in predictions),
                    "run_size": len(rows), "smoke_only": bool(cli.limit)})
    dest = Path(cli.output)
    dest.mkdir(parents=True, exist_ok=True)
    write_jsonl(dest / "predictions.jsonl", predictions)
    (dest / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
