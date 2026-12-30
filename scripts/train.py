#!/usr/bin/env python3
"""Run actual PEFT supervised fine-tuning, record measured efficiency metadata."""
import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import yaml
from finetune_lab.core import read_jsonl, training_example, hash_file


def run(config_path):
    import torch
    import transformers
    import peft
    import trl
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    c = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if c["method"] not in ("lora", "qlora"):
        raise ValueError("method must be 'lora' or 'qlora'")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU. Use a GPU notebook/runner, not CPU demo mode.")
    if c["method"] == "qlora":
        import bitsandbytes  # noqa: F401
    seed = int(c["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    out = Path(c["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(c["model_id"], revision=c.get("model_revision", "main"))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train = Dataset.from_list([training_example(x) for x in read_jsonl(c["train_file"])])
    val = Dataset.from_list([training_example(x) for x in read_jsonl(c["val_file"])])
    if not len(train) or not len(val):
        raise ValueError("Training and validation datasets cannot be empty")
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    quant = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
             if c["method"] == "qlora" else None)
    lora = LoraConfig(r=int(c["lora_r"]), lora_alpha=int(c["lora_alpha"]),
                      lora_dropout=float(c["lora_dropout"]), bias="none",
                      target_modules=c["target_modules"], task_type="CAUSAL_LM")
    args = SFTConfig(
        output_dir=str(out), max_length=int(c["max_length"]),
        learning_rate=float(c["learning_rate"]),
        num_train_epochs=float(c["num_train_epochs"]),
        per_device_train_batch_size=int(c["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(c["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(c["gradient_accumulation_steps"]),
        warmup_ratio=float(c["warmup_ratio"]), weight_decay=float(c["weight_decay"]),
        logging_steps=int(c["logging_steps"]), save_strategy=c["save_strategy"],
        eval_strategy=c["eval_strategy"], save_total_limit=int(c["save_total_limit"]),
        max_grad_norm=float(c["max_grad_norm"]),
        seed=seed, data_seed=seed, gradient_checkpointing=True,
        bf16=bf16, fp16=not bf16, report_to="none",
        # Dolly is structured prompt/completion; loss on assistant completion only.
        completion_only_loss=True,
        model_init_kwargs={"dtype": dtype, "revision": c.get("model_revision", "main")},
        )
    started = time.perf_counter()
    trainer = SFTTrainer(
        model=c["model_id"], args=args, train_dataset=train,
        eval_dataset=val, processing_class=tokenizer,
        peft_config=lora, quantization_config=quant)
    model = trainer.model
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    train_output = trainer.train()
    train_seconds = time.perf_counter() - started
    eval_metrics = trainer.evaluate()
    trainer.save_model(str(out / "adapter"))
    tokenizer.save_pretrained(str(out / "adapter"))
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2, default=str))
    measurements = {
        "status": "trained", "model_id": c["model_id"], "method": c["method"],
        "configuration": c, "config_sha256": hash_file(config_path),
        "dataset_hashes": {s: hash_file(c[f"{s}_file"]) for s in ["train", "val", "test"]},
        "train_rows": len(train), "validation_rows": len(val),
        "trainable_parameters": trainable, "model_parameters_in_loaded_representation": total,
        "trainable_parameter_pct_of_loaded_representation": 100 * trainable / total,
        "training_duration_seconds": train_seconds,
        "max_cuda_memory_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "max_cuda_memory_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "precision_compute": str(dtype), "quantization": "4-bit NF4 + double quant" if quant else "none",
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "trl_version": trl.__version__, "peft_version": peft.__version__,
        "platform": platform.platform(), "train_metrics": train_output.metrics,
        "validation_metrics": eval_metrics,
        "note": "Percentage denominator counts parameters of loaded model; not quantized memory bytes."}
    path = out / "training_metrics.json"
    path.write_text(json.dumps(measurements, indent=2, default=str), encoding="utf-8")
    print(json.dumps(measurements, indent=2, default=str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/qwen_05b_qlora.yaml")
    cli = parser.parse_args()
    run(cli.config)
