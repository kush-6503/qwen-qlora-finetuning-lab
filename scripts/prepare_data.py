#!/usr/bin/env python3
"""Fetch Dolly 15k or transform an explicitly provided offline JSONL dataset."""
import argparse
import json
from collections import Counter
from pathlib import Path

from finetune_lab.core import prepare_rows, split_rows, read_jsonl, write_jsonl, hash_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["dolly", "jsonl"], default="dolly")
    parser.add_argument("--input", help="Path to JSONL (for --source jsonl)")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="0 means full dataset; nonzero for smoke tests")
    args = parser.parse_args()
    if args.source == "dolly":
        from datasets import load_dataset
        raw = list(load_dataset("databricks/databricks-dolly-15k", split="train"))
        source_name = "databricks/databricks-dolly-15k"
    else:
        if not args.input:
            parser.error("--input required with --source jsonl")
        raw = list(read_jsonl(args.input))
        source_name = args.input
    # Use a seeded shuffle before subsampling; --limit is only for development.
    if args.limit:
        import random
        random.Random(args.seed).shuffle(raw)
        raw = raw[:args.limit]
    rows, clean_stats = prepare_rows(raw)
    partitions = split_rows(rows, seed=args.seed)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    for name, data in partitions.items():
        write_jsonl(root / f"{name}.jsonl", data)
    manifest = {"source": source_name, "original_rows_used": len(raw),
                "seed": args.seed, "cleanup": clean_stats,
                "partition_sizes": {k: len(v) for k, v in partitions.items()},
                "categories": {k: dict(Counter(r["category"] for r in v))
                               for k, v in partitions.items()},
                "hashes": {k: hash_file(root / f"{k}.jsonl") for k in partitions},
                "held_out_test_policy": "evaluate once for final report; tune with validation only"}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
