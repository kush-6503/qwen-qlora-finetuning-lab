"""Plot only measured before-after comparison data; no manufactured metrics."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--comparison", default="results/comparison.json")
    p.add_argument("--output", default="results/metric_comparison.png")
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = json.loads(Path(a.comparison).read_text())
    keys = ["exact_match", "token_f1", "rouge_l_f1"]
    x = list(range(len(keys)))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([i - 0.18 for i in x], [data["base_metrics"][k] for k in keys],
           width=0.36, label="Base model")
    ax.bar([i + 0.18 for i in x], [data["adapter_metrics"][k] for k in keys],
           width=0.36, label="Fine-tuned adapter")
    ax.set_xticks(x, ["Exact match", "Token F1", "ROUGE-L F1"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Held-out score")
    ax.legend()
    ax.set_title("Base vs adapter (measured held-out results)")
    fig.tight_layout()
    dest = Path(a.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=160)
    print(dest)


if __name__ == "__main__":
    main()
