#!/usr/bin/env python3
"""Reject mismatched or smoke-only comparisons; paired bootstrap improvement."""
import argparse
import json
from pathlib import Path
from finetune_lab.core import read_jsonl, evaluate_pairs, bootstrap_delta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Directory output by evaluate.py")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--output", default="results/comparison.json")
    a = ap.parse_args()
    root_b, root_t = Path(a.base), Path(a.adapter)
    mb = json.loads((root_b / "metrics.json").read_text())
    mt = json.loads((root_t / "metrics.json").read_text())
    if mb["test_sha256"] != mt["test_sha256"]:
        raise ValueError("Refusing comparison: different test datasets")
    if mb["generation"] != mt["generation"]:
        raise ValueError("Refusing comparison: different decoding parameters")
    if mb.get("smoke_only") or mt.get("smoke_only"):
        raise ValueError("Refusing final comparison: smoke-only runs")
    base = list(read_jsonl(root_b / "predictions.jsonl"))
    tuned = list(read_jsonl(root_t / "predictions.jsonl"))
    if len({r["id"] for r in base}) != len(base) or len({r["id"] for r in tuned}) != len(tuned):
        raise ValueError("Duplicate prediction IDs")
    evaluate_pairs(base)
    evaluate_pairs(tuned)
    result = {"base_metrics": mb["overall"], "adapter_metrics": mt["overall"],
              "paired_bootstrap_deltas": {
                  metric: bootstrap_delta(base, tuned, metric) for metric in
                  ["exact_match", "token_f1", "rouge_l_f1"]},
              "base_mean_latency_seconds": mb["mean_latency_seconds_per_example"],
              "adapter_mean_latency_seconds": mt["mean_latency_seconds_per_example"],
              "test_sha256": mb["test_sha256"],
              "warning": "Lexical metrics on open-ended Dolly answers are limited: interpret with category examples and human review."}
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
