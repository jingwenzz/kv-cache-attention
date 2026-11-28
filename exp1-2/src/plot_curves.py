"""Regenerate Steps 1–2 figures and report table from saved results; no GPU required."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
parser.add_argument("--figures-dir", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
args = parser.parse_args()
RESULTS = args.results_dir.resolve()
FIGURES = args.figures_dir.resolve()
FIGURES.mkdir(parents=True, exist_ok=True)
MODELS = {
    "smollm2": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "qwen2_5": "Qwen/Qwen2.5-1.5B-Instruct",
}

def display(table):
    print(table.to_string(index=False))

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

summary_path = RESULTS / "cache_summary.csv"
assert summary_path.exists(), "Run Cell 4 with RUN_FULL=True first."

summary = pd.read_csv(summary_path)
GIB = 2**30
COLORS = {"smollm2": "tab:blue", "qwen2_5": "tab:orange"}


def load_metadata(name):
    path = RESULTS / f"{name}_sweep.metadata.json"
    return json.loads(path.read_text())


def bytes_per_token(metadata, element_bytes=2):
    d = metadata["dimensions"]
    return (
        2 * d["layers"] * d["kv_heads"]
        * d["head_dim"] * element_bytes
    )


metadata = {name: load_metadata(name) for name in MODELS}

# Figure 1:
# Left: measurements within the shared tested range.
# Right: theoretical crossovers, including unmeasured regions.
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

lengths = np.linspace(0, 8192, 300)

for name, model_id in MODELS.items():
    color = COLORS[name]
    slope = bytes_per_token(metadata[name])
    data = summary[summary["model_id"] == model_id].sort_values("seq_len")

    axes[0].plot(
        lengths, lengths * slope / GIB,
        color=color, label=f"{name}: FP16 formula",
    )
    axes[0].scatter(
        data["seq_len"], data["cache_tensor_bytes"] / GIB,
        color=color, marker="o", label=f"{name}: KV payload",
    )
    axes[0].scatter(
        data["seq_len"], data["retained_delta_bytes"] / GIB,
        color=color, marker="x", label=f"{name}: retained delta",
    )

axes[0].set(
    title="Measured range: batch size = 1",
    xlabel="Sequence length (tokens)",
    ylabel="Memory (GiB)",
    xlim=(0, 8500),
)
axes[0].grid(alpha=0.25)
axes[0].legend(fontsize=8)

crossovers = {
    name: metadata[name]["weight_bytes"] / bytes_per_token(metadata[name])
    for name in MODELS
}

x_max = max(8192, max(crossovers.values()) * 1.15)
extended = np.linspace(0, x_max, 500)

axes[1].axvspan(
    8192, x_max, color="gray", alpha=0.12,
    label="Beyond shared measured range",
)

for name in MODELS:
    info = metadata[name]
    color = COLORS[name]
    slope = bytes_per_token(info)
    weights = info["weight_bytes"]
    cross = crossovers[name]
    valid = info["max_position_embeddings"]

    axes[1].plot(
        extended, extended * slope / GIB,
        "--", color=color, label=f"{name}: theoretical KV",
    )
    axes[1].axhline(
        weights / GIB, color=color, linestyle=":",
        label=f"{name}: parameter storage",
    )
    axes[1].scatter([cross], [weights / GIB], color=color)
    axes[1].annotate(
        f"{name}: {cross:,.0f} tokens",
        (cross, weights / GIB),
        xytext=(4, 7), textcoords="offset points", fontsize=8,
    )
    axes[1].axvline(
        valid, color=color, alpha=0.35, linewidth=1,
        label=f"{name}: configured context limit",
    )

axes[1].set(
    title="Theoretical extrapolation; no measurements in extended range",
    xlabel="Sequence length (tokens)",
    ylabel="Memory (GiB)",
    xlim=(0, x_max),
)
axes[1].grid(alpha=0.25)
axes[1].legend(fontsize=7)

fig.suptitle("Figure 1. FP16 KV cache: formula, measurements and weight crossover")
fig.tight_layout()
fig.savefig(FIGURES / "fig1_cache_vs_length.png", dpi=200)
fig.savefig(FIGURES / "fig1_cache_vs_length.pdf")
plt.close(fig)

# Figure 2: theoretical payload only.
fig, ax = plt.subplots(figsize=(8, 5))

for name in MODELS:
    color = COLORS[name]
    for element_bytes, dtype, style in [
        (2, "FP16", "-"),
        (1, "FP8", "--"),
    ]:
        slope = bytes_per_token(metadata[name], element_bytes)
        ax.plot(
            lengths, lengths * slope / GIB,
            linestyle=style, color=color,
            label=f"{name}: {dtype}",
        )

ax.set(
    title="Figure 2. Theoretical raw KV payload: FP16 vs FP8",
    xlabel="Sequence length (tokens)",
    ylabel="KV cache payload (GiB)",
)
ax.grid(alpha=0.25)
ax.legend()
fig.text(
    0.5, 0.01,
    "Batch size = 1. FP8 is theoretical; metadata and temporary buffers excluded.",
    ha="center", fontsize=9,
)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(FIGURES / "fig2_fp16_vs_fp8.png", dpi=200)
fig.savefig(FIGURES / "fig2_fp16_vs_fp8.pdf")
plt.close(fig)

# Report-ready table.
table = summary.copy()
for column in [
    "formula_bytes", "cache_tensor_bytes",
    "cache_storage_bytes", "retained_delta_bytes", "peak_delta_bytes",
]:
    table[column.replace("_bytes", "_GiB")] = table[column] / GIB

display(table[[
    "model_id", "seq_len",
    "formula_GiB", "cache_tensor_GiB", "cache_storage_GiB",
    "retained_delta_GiB", "peak_delta_GiB",
]])
table.to_csv(RESULTS / "report_table.csv", index=False)

if (RESULTS / "oom_boundaries.csv").exists():
    display(pd.read_csv(RESULTS / "oom_boundaries.csv"))
