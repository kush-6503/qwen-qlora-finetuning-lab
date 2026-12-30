"""Interactive before/after single prompt generator (requires downloaded model)."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", default="", help="Optional trained adapter folder")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
             else torch.float16 if torch.cuda.is_available() else torch.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    if args.adapter:
        if not Path(args.adapter).is_dir():
            raise FileNotFoundError(args.adapter)
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model = model.to(device).eval()
    messages = [{"role": "system", "content": "You are a helpful, accurate assistant."},
                {"role": "user", "content": args.prompt}]
    inputs = tokenizer(tokenizer.apply_chat_template(messages, tokenize=False,
                      add_generation_prompt=True), return_tensors="pt").to(device)
    with torch.inference_mode():
        result = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                do_sample=False, pad_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(result[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
