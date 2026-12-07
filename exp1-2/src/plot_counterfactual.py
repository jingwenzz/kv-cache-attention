"""Figure 3: isolate the attention variant by holding Qwen2.5-1.5B's shape fixed.

Adds to plot_curves.py (which is unchanged). The SmolLM2 vs Qwen2.5 ratio (6.9x) mixes
three differences: KV heads (32 vs 2), layers (24 vs 28) and head_dim (64 vs 128).
Here only the number of KV heads changes, on Qwen2.5-1.5B's own layers and head_dim:
  MHA (12 KV heads, counterfactual) -> GQA (2, measured) -> MQA (1, counterfactual).
Counterfactual sizes come from the cache formula, which matches all 30 measurements.
No GPU needed; reads results/cache_summary.csv and results/*_sweep.metadata.json.
"""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
parser.add_argument("--figures-dir", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
args = parser.parse_args()
RESULTS, FIGURES = args.results_dir.resolve(), args.figures_dir.resolve()
FIGURES.mkdir(parents=True, exist_ok=True)

GIB, KIB = 2**30, 2**10
summary = pd.read_csv(RESULTS / "cache_summary.csv")
meta = {n: json.loads((RESULTS / f"{n}_sweep.metadata.json").read_text()) for n in ("smollm2", "qwen2_5")}
q, s = meta["qwen2_5"]["dimensions"], meta["smollm2"]["dimensions"]


def per_token(layers, kv_heads, head_dim, element_bytes=2):
    return 2 * layers * kv_heads * head_dim * element_bytes


variants = [  # label, bytes/token, measured?, color, style
    (f"Qwen2.5-1.5B as MHA ({q['query_heads']} KV heads, formula)",
     per_token(q["layers"], q["query_heads"], q["head_dim"]), False, "tab:blue", "--"),
    (f"Qwen2.5-1.5B, GQA ({q['kv_heads']} KV heads, measured)",
     per_token(q["layers"], q["kv_heads"], q["head_dim"]), True, "tab:orange", "-"),
    ("Qwen2.5-1.5B as MQA (1 KV head, formula)",
     per_token(q["layers"], 1, q["head_dim"]), False, "tab:green", "--"),
]
smol_bpt = per_token(s["layers"], s["kv_heads"], s["head_dim"])
mha_bpt = variants[0][1]

fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.35, 1]})

# Left: cache vs length, Qwen2.5 shape fixed; SmolLM2 measured as a grey reference.
ax = axes[0]
x = np.linspace(0, 8192, 300)
for label, bpt, measured, color, style in variants:
    ax.plot(x, x * bpt / GIB, style, color=color, lw=2, label=label)
    ax.annotate(f"{8192 * bpt / GIB:.2f} GiB", (8192, 8192 * bpt / GIB), xytext=(6, -3),
                textcoords="offset points", fontsize=9, color=color)
gqa = summary[summary.model_id == meta["qwen2_5"]["model_id"]].sort_values("seq_len")
ax.scatter(gqa.seq_len, gqa.cache_tensor_bytes / GIB, color="tab:orange", zorder=3, label="Qwen2.5 GQA: measured KV payload")
smol = summary[summary.model_id == meta["smollm2"]["model_id"]].sort_values("seq_len")
ax.plot(x, x * smol_bpt / GIB, ":", color="grey", lw=1.5, label="SmolLM2-1.7B, MHA (other model, for reference)")
ax.scatter(smol.seq_len, smol.cache_tensor_bytes / GIB, color="grey", marker="x", zorder=3, label="SmolLM2: measured KV payload")
ax.set(title="Same model shape, only the number of KV heads changes (batch = 1, FP16)",
       xlabel="Sequence length (tokens)", ylabel="KV cache (GiB)", xlim=(0, 9300))
ax.grid(alpha=0.25)
ax.legend(fontsize=8, loc="upper left")

# Right: bytes per token, with reduction relative to Qwen2.5-as-MHA.
ax = axes[1]
bars = [("SmolLM2\nMHA (measured)", smol_bpt, "grey")] + [
    (n, b, c) for n, b, c in [
        ("Qwen2.5\nas MHA (formula)", variants[0][1], "tab:blue"),
        ("Qwen2.5\nGQA (measured)", variants[1][1], "tab:orange"),
        ("Qwen2.5\nas MQA (formula)", variants[2][1], "tab:green"),
    ]]
pos = np.arange(len(bars))
ax.bar(pos, [b / KIB for _, b, _ in bars], color=[c for _, _, c in bars], width=0.6)
for i, (name, b, _) in enumerate(bars):
    note = f"{b / KIB:.0f} KiB"
    if i >= 2:
        note += f"\n{mha_bpt / b:.0f}x smaller"
    ax.text(i, b / KIB + 3, note, ha="center", va="bottom", fontsize=9)
ax.set_xticks(pos, [n for n, _, _ in bars], fontsize=9)
ax.set(ylabel="KV cache per token (KiB, FP16)", ylim=(0, smol_bpt / KIB * 1.25),
       title="Per-token cache; reduction vs Qwen2.5 as MHA")
ax.grid(axis="y", alpha=0.25)

fig.suptitle("Figure 3. Isolating the attention variant: MHA vs GQA vs MQA on one model shape")
fig.text(0.5, 0.01,
         f"Cross-model ratio SmolLM2 / Qwen2.5 GQA = {smol_bpt / variants[1][1]:.1f}x also reflects layers "
         f"({s['layers']} vs {q['layers']}) and head_dim ({s['head_dim']} vs {q['head_dim']}); "
         f"within Qwen2.5 the KV-head reduction alone is {q['query_heads'] // q['kv_heads']}x (GQA) and "
         f"{q['query_heads']}x (MQA). Formula lines are exact for measured points (30/30).",
         ha="center", fontsize=8.5)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(FIGURES / "fig3_attention_variant_counterfactual.png", dpi=200)
fig.savefig(FIGURES / "fig3_attention_variant_counterfactual.pdf")
plt.close(fig)

rows = [dict(variant=v[0], bytes_per_token=v[1], KiB_per_token=v[1] / KIB, GiB_at_8192=8192 * v[1] / GIB,
             GiB_at_32768=32768 * v[1] / GIB, reduction_vs_mha=mha_bpt / v[1]) for v in variants]
rows.insert(0, dict(variant="SmolLM2-1.7B, MHA (measured)", bytes_per_token=smol_bpt, KiB_per_token=smol_bpt / KIB,
                    GiB_at_8192=8192 * smol_bpt / GIB, GiB_at_32768=float("nan"), reduction_vs_mha=float("nan")))
table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv(RESULTS / "attention_variant_counterfactual.csv", index=False)
