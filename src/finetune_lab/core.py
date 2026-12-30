"""Data and evaluation functions shared by CLI and unit tests.

None of the metrics here are model runs by themselves. All measured results must
come from actual generated predictions stored by evaluate.py.
"""
from __future__ import annotations
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL {path}:{number}") from exc


def write_jsonl(path, rows):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def normalize(text):
    return " ".join(str(text).lower().split())


def group_id(instruction, context):
    """Prevent same input/context from occurring in multiple splits."""
    content = normalize(instruction) + "\x1e" + normalize(context)
    return hashlib.sha256(content.encode()).hexdigest()


def prepare_rows(raw_rows):
    rows, seen_inputs, stats = [], set(), Counter()
    for index, item in enumerate(raw_rows):
        instruction = str(item.get("instruction") or "").strip()
        context = str(item.get("context") or "").strip()
        answer = str(item.get("response") or "").strip()
        category = str(item.get("category") or "unknown")
        if not instruction or not answer:
            stats["missing_content"] += 1
            continue
        key = group_id(instruction, context)
        if key in seen_inputs:
            stats["duplicate_input"] += 1
            continue
        seen_inputs.add(key)
        rows.append({"id": key[:16], "instruction": instruction, "context": context,
                     "response": answer, "category": category, "group_id": key,
                     "source_index": index})
    stats["retained"] = len(rows)
    return rows, dict(stats)


def split_rows(rows, seed=42, train_fraction=0.8, val_fraction=0.1):
    if not (0 < train_fraction < 1 and 0 < val_fraction < 1 and train_fraction + val_fraction < 1):
        raise ValueError("Must leave a positive held-out test fraction")
    # A reproducible, category-aware split. Existing input duplicates were removed earlier.
    buckets = {}
    for row in rows:
        buckets.setdefault(row["category"], []).append(row)
    partitions = {"train": [], "val": [], "test": []}
    for category in sorted(buckets):
        bucket = sorted(buckets[category], key=lambda r: r["group_id"])
        random.Random(f"{seed}:{category}").shuffle(bucket)
        count = len(bucket)
        a = int(count * train_fraction)
        b = int(count * (train_fraction + val_fraction))
        partitions["train"].extend(bucket[:a])
        partitions["val"].extend(bucket[a:b])
        partitions["test"].extend(bucket[b:])
    for name, bucket in partitions.items():
        random.Random(f"{seed}:{name}:final").shuffle(bucket)
    assert_split_isolation(partitions)
    return partitions


def assert_split_isolation(partitions):
    ids = {}
    for split_name, rows in partitions.items():
        for row in rows:
            key = row["group_id"]
            if key in ids:
                raise ValueError(f"Input leak: group {key} in both {ids[key]} and {split_name}")
            ids[key] = split_name


def user_prompt(item):
    instruction, context = item["instruction"], item.get("context") or ""
    return f"{instruction}\n\nContext:\n{context}" if context.strip() else instruction


def training_example(item):
    return {"prompt": [{"role": "system", "content": "You are a helpful, accurate assistant."},
                       {"role": "user", "content": user_prompt(item)}],
            "completion": [{"role": "assistant", "content": item["response"]}]}


def tokens(text):
    return re.findall(r"\w+", str(text).lower(), flags=re.UNICODE)


def exact_match(prediction, reference):
    return float(normalize(prediction) == normalize(reference))


def token_f1(prediction, reference):
    pred, gold = Counter(tokens(prediction)), Counter(tokens(reference))
    overlap = sum((pred & gold).values())
    if not pred and not gold:
        return 1.0
    if not pred or not gold or not overlap:
        return 0.0
    precision = overlap / sum(pred.values())
    recall = overlap / sum(gold.values())
    return 2 * precision * recall / (precision + recall)


def rouge_l_f1(prediction, reference):
    left, right = tokens(prediction), tokens(reference)
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    previous = [0] * (len(right) + 1)
    for word in left:
        current = [0]
        for j, other in enumerate(right, 1):
            current.append(previous[j-1] + 1 if word == other else max(current[-1], previous[j]))
        previous = current
    lcs = previous[-1]
    return 2 * lcs / (len(left) + len(right))


def evaluate_pairs(pairs):
    rows = list(pairs)
    if not rows:
        raise ValueError("No prediction rows")
    keys = ["exact_match", "token_f1", "rouge_l_f1"]
    total = {k: 0.0 for k in keys}
    per_category = {}
    for row in rows:
        scores = {"exact_match": exact_match(row["prediction"], row["reference"]),
                  "token_f1": token_f1(row["prediction"], row["reference"]),
                  "rouge_l_f1": rouge_l_f1(row["prediction"], row["reference"])}
        row["scores"] = scores
        for key in keys:
            total[key] += scores[key]
        per_category.setdefault(row.get("category", "unknown"), []).append(scores)
    return {"sample_count": len(rows),
            "overall": {k: total[k] / len(rows) for k in keys},
            "per_category": {c: {k: sum(r[k] for r in group) / len(group) for k in keys}
                             for c, group in sorted(per_category.items())}}


def bootstrap_delta(base, tuned, metric="token_f1", n_boot=2000, seed=42):
    """Paired bootstrap over matching IDs; 95% percentile CI, not causal significance."""
    b = {r["id"]: r["scores"][metric] for r in base}
    t = {r["id"]: r["scores"][metric] for r in tuned}
    if b.keys() != t.keys() or not b:
        raise ValueError("Prediction files must contain identical, nonempty IDs")
    ids = sorted(b)
    diffs = [t[key] - b[key] for key in ids]
    rng = random.Random(seed)
    estimates = [sum(rng.choices(diffs, k=len(diffs))) / len(diffs)
                 for _ in range(n_boot)]
    estimates.sort()
    return {"mean_delta": sum(diffs) / len(diffs),
            "bootstrap_ci95": [estimates[int(0.025 * (n_boot-1))],
                               estimates[int(0.975 * (n_boot-1))]],
            "n_pairs": len(ids), "metric": metric}


def hash_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
