"""Generate SMALL SYNTHETIC toy records to exercise data plumbing, NOT benchmark LLM quality."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="data/sample/toy_instructions.jsonl")
    p.add_argument("--count", type=int, default=120)
    a = p.parse_args()
    if a.count < 30:
        raise ValueError("At least 30 toy rows required for split smoke tests")
    dest = Path(a.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        for n in range(a.count):
            if n % 3 == 0:
                record = {"instruction": f"Add {n} and {n + 2}.", "context": "",
                          "response": str(2*n+2), "category": "arithmetic"}
            elif n % 3 == 1:
                record = {"instruction": f"Return the uppercase spelling of token{n}.",
                          "context": "", "response": f"TOKEN{n}", "category": "formatting"}
            else:
                record = {"instruction": f"Is {n} divisible by 2? Answer yes or no.",
                          "context": "", "response": "yes" if n % 2 == 0 else "no",
                          "category": "classification"}
            f.write(json.dumps(record) + "\n")
    print(f"Created {a.count} SYNTHETIC, NON-BENCHMARK records at {dest}")


if __name__ == "__main__":
    main()
