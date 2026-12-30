"""Local-only Streamlit visualization of actual experiment artifacts."""
import json
from pathlib import Path
import streamlit as st

st.set_page_config(page_title="Fine-Tuning Experiment Results", layout="wide")
st.title("Qwen LoRA / QLoRA Experiment Tracker")
st.caption("Displays only saved experiment results; no benchmark scores are hardcoded.")
path = st.text_input("Comparison JSON path", "results/comparison.json")
file = Path(path)
if not file.is_file():
    st.info("No results yet. Run data preparation, train, evaluate base and adapter, then compare.")
    st.stop()
comparison = json.loads(file.read_text())
metric_rows = [{"Metric": k, "Base": round(comparison["base_metrics"][k], 4),
                "Adapter": round(comparison["adapter_metrics"][k], 4),
                "Delta": round(comparison["paired_bootstrap_deltas"][k]["mean_delta"], 4)}
               for k in comparison["base_metrics"]]
st.dataframe(metric_rows, hide_index=True, use_container_width=True)
st.bar_chart({r["Metric"]: {"Base": r["Base"], "Adapter": r["Adapter"]}
              for r in metric_rows})
st.subheader("95% paired bootstrap intervals")
for metric, obj in comparison["paired_bootstrap_deltas"].items():
    st.write(f"{metric}: {obj['mean_delta']:+.4f} (95% CI: {obj['bootstrap_ci95']})")
st.warning(comparison["warning"])
