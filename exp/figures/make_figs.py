"""Slide and report figures for steps 3-5: accuracy vs length, depth x length heatmaps, and the report figures (quantization, eviction)."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Run from anywhere: python exp/figures/make_figs.py
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "step3-4_needle_v2_ruler", "results")    # FP16 / FP8 accuracy runs
R4 = os.path.join(HERE, "..", "step4_fp8_analysis", "results")        # INT4 runs (step 4c)
OUT = HERE
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"fp16": "#257de0", "fp8_e4m3": "#f47230", "fp8_e5m2": "#00b894", "int4": "#6a4ce2"}
MARK = {"fp16": "o", "fp8_e4m3": "s", "fp8_e5m2": "^", "int4": "D"}
NAME = {"fp16": "FP16", "fp8_e4m3": "FP8 e4m3", "fp8_e5m2": "FP8 e5m2", "int4": "INT4"}
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "text.color": TXT, "axes.spines.top": False, "axes.spines.right": False})

def load(task, model, mode):
    p = f"{R}/ruler_{task}_{model}_{mode}.jsonl"
    if not os.path.exists(p): p = f"{R4}/ruler_{task}_{model}_{mode}.jsonl"
    return [r for r in map(json.loads, open(p)) if r["status"] == "ok"]

def acc_by(rows, key):
    d = {}
    for r in rows: d.setdefault(key(r), []).append(r["correct"])
    return {k: (100 * np.mean(v), len(v)) for k, v in sorted(d.items())}

MODELS = [("Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B (GQA)", ["fp16", "fp8_e4m3", "fp8_e5m2"]),
          ("Qwen3-4B", "Qwen3-4B (GQA)", ["fp16", "fp8_e4m3", "fp8_e5m2", "int4"])]
TASKS = [("single", "single needle"), ("multikey", "multikey (3 distractors)")]

# ---------- curves: accuracy vs length ----------
fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharey=True)
for i, (model, mlabel, modes) in enumerate(MODELS):
    for j, (task, tlabel) in enumerate(TASKS):
        ax = axes[i, j]
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ends = {}
        for mode in modes:
            a = acc_by(load(task, model, mode), lambda r: r["length"])
            xs = list(a); ys = [a[x][0] for x in xs]; n = a[xs[0]][1]
            ax.plot(range(len(xs)), ys, color=COL[mode], lw=2, marker=MARK[mode], ms=7,
                    mec="white", mew=1.5, label=NAME[mode], zorder=3 if mode != "fp16" else 4,
                    ls="-" if mode != "fp16" else (0, (4, 2)) if all(y == 100 for y in ys) else "-")
            ends[mode] = ys[-1]
        # end labels only where they do not collide with another line's end
        for mode, y in ends.items():
            if all(abs(y - y2) >= 5 for m2, y2 in ends.items() if m2 != mode):
                ax.annotate(f"{y:.0f}", (len(xs) - 1, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=TXT)
        if model == "Qwen3-4B":
            ax.text(0.03, 0.9, "FP16, e4m3, e5m2: 100% at every length", transform=ax.transAxes, fontsize=9, color=TXT, va="top")
        ax.set_xticks(range(len(xs))); ax.set_xticklabels([f"{x // 1024}K" for x in xs])
        ax.set_xlim(-0.3, len(xs) - 0.4); ax.set_ylim(0, 108)
        ax.set_title(f"{mlabel}, {tlabel}  (n = {n} per point)", fontsize=10.5, loc="left", color=TXT)
        if j == 0: ax.set_ylabel("accuracy (%)")
        if i == 1: ax.set_xlabel("context length (tokens)")
h, l = axes[1, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Needle retrieval (RULER NIAH) with a simulated quantized KV cache, Tesla T4", y=1.04, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(f"{OUT}/fig_accuracy_vs_length.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------- heatmaps: depth x length, one row of cache modes ----------
from matplotlib.colors import ListedColormap, BoundaryNorm
cmap = ListedColormap(SEQ); norm = BoundaryNorm([0, 30, 50, 70, 80, 90, 95, 100.01], cmap.N)

def heat_row(task, model, mlabel, modes, fname):
    fig, axes = plt.subplots(1, len(modes), figsize=(3.3 * len(modes), 3.4), sharey=True)
    for ax, mode in zip(np.atleast_1d(axes), modes):
        rows = load(task, model, mode)
        Ls = sorted({r["length"] for r in rows}); Ds = sorted({r["depth"] for r in rows})
        M = np.zeros((len(Ds), len(Ls))); N = np.zeros_like(M)
        for r in rows:
            M[Ds.index(r["depth"]), Ls.index(r["length"])] += r["correct"]; N[Ds.index(r["depth"]), Ls.index(r["length"])] += 1
        A = 100 * M / N
        ax.imshow(A, cmap=cmap, norm=norm, aspect="auto")
        for (yy, xx), v in np.ndenumerate(A):
            ax.text(xx, yy, f"{v:.0f}", ha="center", va="center", fontsize=8.5, color="white" if v >= 70 else TXT)
        ax.set_xticks(range(len(Ls))); ax.set_xticklabels([f"{x // 1024}K" for x in Ls])
        ax.set_yticks(range(len(Ds))); ax.set_yticklabels([f"{d}%" for d in Ds])
        for s in ax.spines.values(): s.set_visible(False)
        ax.tick_params(length=0)
        tot = 100 * M.sum() / N.sum()
        ax.set_title(f"{NAME[mode]}  ({tot:.0f}% overall)", fontsize=10, color=TXT)
        ax.set_xlabel("context length")
    np.atleast_1d(axes)[0].set_ylabel("needle depth")
    fig.suptitle(f"{mlabel}, {task} task: accuracy (%) per cell, n = {int(N[0,0])} per cell", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{fname}", dpi=200, bbox_inches="tight"); plt.close(fig)

heat_row("multikey", "Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B", ["fp16", "fp8_e4m3", "fp8_e5m2"], "heatmap_qwen2.5-0.5b_multikey.png")
heat_row("single", "Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B", ["fp16", "fp8_e4m3", "fp8_e5m2"], "heatmap_qwen2.5-0.5b_single.png")
heat_row("multikey", "Qwen3-4B", "Qwen3-4B", ["fp16", "fp8_e4m3", "fp8_e5m2", "int4"], "heatmap_qwen3-4b_multikey.png")
heat_row("single", "Qwen3-4B", "Qwen3-4B", ["fp16", "fp8_e4m3", "fp8_e5m2", "int4"], "heatmap_qwen3-4b_single.png")
print(sorted(os.listdir(OUT)))

# ---------- slide version: multikey only, two panels, larger type ----------
plt.rcParams.update({"font.size": 14})
fig, axes = plt.subplots(1, 2, figsize=(10, 6.4), sharey=True)
for ax, (model, mlabel, modes) in zip(axes, MODELS):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ends = {}
    for mode in modes:
        a = acc_by(load("multikey", model, mode), lambda r: r["length"])
        xs = list(a); ys = [a[x][0] for x in xs]; n = a[xs[0]][1]
        ax.plot(range(len(xs)), ys, color=COL[mode], lw=2.5, marker=MARK[mode], ms=9, mec="white", mew=1.5,
                label=NAME[mode], zorder=4 if mode == "fp16" else 3,
                ls=(0, (4, 2)) if mode == "fp16" and all(y == 100 for y in ys) else "-")
        ends[mode] = ys[-1]
    for mode, y in ends.items():
        if all(abs(y - y2) >= 6 for m2, y2 in ends.items() if m2 != mode):
            ax.annotate(f"{y:.0f}", (len(xs) - 1, y), xytext=(9, 0), textcoords="offset points", va="center", fontsize=13, color=TXT)
    if model == "Qwen3-4B":
        ax.text(0.04, 0.89, "FP16, e4m3, e5m2: 100%", transform=ax.transAxes, fontsize=13, color=TXT, va="top")
    ax.set_xticks(range(len(xs))); ax.set_xticklabels([f"{x // 1024}K" for x in xs])
    ax.set_xlim(-0.3, len(xs) - 0.35); ax.set_ylim(0, 108)
    ax.set_title(f"{mlabel}  (n = {n} per point)", fontsize=14, loc="left", color=TXT)
    ax.set_xlabel("context length (tokens)")
axes[0].set_ylabel("accuracy (%)")
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{OUT}/fig_slide_multikey.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# ---------- slide 1: Qwen2.5-0.5B, single and multikey, two panels ----------
plt.rcParams.update({"font.size": 14})
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)   # wide, for a slide
model, mlabel, modes = MODELS[0]
for ax, (task, tlabel) in zip(axes, TASKS):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ends = {}
    for mode in modes:
        a = acc_by(load(task, model, mode), lambda r: r["length"])
        xs = list(a); ys = [a[x][0] for x in xs]; n = a[xs[0]][1]
        ax.plot(range(len(xs)), ys, color=COL[mode], lw=2.5, marker=MARK[mode], ms=9, mec="white", mew=1.5,
                label=NAME[mode], zorder=4 if mode == "fp16" else 3)
        ends[mode] = ys[-1]
    for mode, y in ends.items():
        if all(abs(y - y2) >= 6 for m2, y2 in ends.items() if m2 != mode):
            ax.annotate(f"{y:.0f}", (len(xs) - 1, y), xytext=(9, 0), textcoords="offset points", va="center", fontsize=13, color=TXT)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels([f"{x // 1024}K" for x in xs])
    ax.set_xlim(-0.3, len(xs) - 0.35); ax.set_ylim(0, 108)
    ax.set_title(f"Qwen2.5-0.5B, {tlabel}\n(n = {n} per point, Tesla T4)", fontsize=14, loc="left", color=TXT)
    ax.set_xlabel("context length (tokens)")
axes[0].set_ylabel("accuracy (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{OUT}/fig_slide_qwen2.5-0.5b_tasks.png", dpi=220, bbox_inches="tight"); plt.close(fig)


# ======================= report figures (ACL two-column paper) =======================
# Paper style: Times-like serif text at 8 pt (body is 11 pt), thin black axes with ticks inside,
# light dashed grid, small markers, TrueType fonts embedded in the PDF (ACL requires embedded fonts).
# Sizes: ACL column width 7.7 cm = 3.03 in, text width 16 cm = 6.3 in.
R5 = os.path.join(HERE, "..", "step5_eviction", "results")           # eviction runs (step 5)
COLW, TEXTW = 3.03, 6.3
PAPER = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black",
    "xtick.color": "black", "ytick.color": "black",
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "in", "ytick.direction": "in",
    "axes.spines.top": True, "axes.spines.right": True,
    "lines.linewidth": 1.1, "lines.markersize": 3.5,
    "legend.frameon": False, "legend.handlelength": 1.8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
}
plt.rcParams.update(PAPER)
GRIDKW = dict(color="0.85", lw=0.4, ls="--")
QNAME = {"fp16": "FP16", "fp8_e4m3": "E4M3", "fp8_e5m2": "E5M2"}

# ---------- Figure 2 (report): Qwen2.5-0.5B, accuracy vs length; full text width (figure*) ----------
fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 1.75), sharey=True)
model, mlabel, modes = MODELS[0]
for ax, (task, tlabel) in zip(axes, [("single", "(a) Single needle"), ("multikey", "(b) Multikey (3 distractors)")]):
    ax.grid(axis="y", **GRIDKW); ax.set_axisbelow(True)
    for mode in modes:
        a = acc_by(load(task, model, mode), lambda r: r["length"])
        xs = list(a)
        ax.plot(range(len(xs)), [a[x][0] for x in xs], color=COL[mode], marker=MARK[mode],
                mec="white", mew=0.4, label=QNAME[mode], zorder=4 if mode == "fp16" else 3)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels([f"{x // 1024}K" for x in xs])
    ax.set_xlim(-0.3, len(xs) - 0.7); ax.set_ylim(40, 102)
    ax.set_title(tlabel); ax.set_xlabel("Context length (tokens)")
axes[0].set_ylabel("Accuracy (%)")
axes[0].legend(loc="lower left", ncol=3)
fig.tight_layout(w_pad=1.5)
fig.savefig(f"{OUT}/fig_report_quant.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(f"{OUT}/fig_report_quant.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# ---------- Figure 3 (report): eviction, accuracy vs needle distance; one column ----------
def load5(mode):
    p = f"{R5}/ruler_single_Qwen2.5-0.5B-Instruct_{mode}.jsonl"
    return {(r["length"], r["depth"], r["variant"]): r["correct"] for r in map(json.loads, open(p)) if r["status"] == "ok"}

f16 = {(r["length"], r["depth"], r["variant"]): r for r in load("single", "Qwen2.5-0.5B-Instruct", "fp16")}
# distance (tokens) from the needle to the end of the prompt, from the FP16 records: the share of the
# prompt after the needle; approximate to within the template length (about 100 tokens)
dist = {k: (1 - r["actual_depth"] / 100) * r["n_tokens"] for k, r in f16.items()}
EDGES = [0, 512, 1024, 2048, 4096, 8192, 16384, float("inf")]
LABS = ["<0.5K", "0.5–1K", "1–2K", "2–4K", "4–8K", "8–16K", ">16K"]
def bin_of(x): return next(i for i in range(len(EDGES) - 1) if x < EDGES[i + 1])
EVM = [("fp16", "Full cache", COL["fp16"], "o"),
       ("evict_w512", "Stream 512", "#00b894", "s"),
       ("evict_w2048", "Stream 2048", COL["fp8_e4m3"], "^"),
       ("h2o_w2048", "H$_2$O 2052", COL["int4"], "D")]
res = {m: ({k: r["correct"] for k, r in f16.items()} if m == "fp16" else load5(m)) for m, *_ in EVM}
keys = sorted(set.intersection(*[set(v) for v in res.values()]))
fig, ax = plt.subplots(figsize=(COLW, 1.9))
ax.grid(axis="y", **GRIDKW); ax.set_axisbelow(True)
print("\nFigure 3: accuracy (%) by needle distance from the end of the prompt")
for m, lab, c, mk in EVM:
    cnt = np.zeros(len(LABS)); hit = np.zeros(len(LABS))
    for k in keys:
        b = bin_of(dist[k]); cnt[b] += 1; hit[b] += res[m][k]
    ys = 100 * hit / np.maximum(cnt, 1)
    ax.plot(range(len(LABS)), ys, color=c, marker=mk, mec="white", mew=0.4, label=lab,
            zorder=4 if m == "fp16" else 3)
    print(f"  {m:12s}", " ".join(f"{y:5.0f}" for y in ys), "| n per bin:", cnt.astype(int).tolist())
for x in (0.5, 2.5):                                                   # 512- and 2048-token window edges
    ax.axvline(x, color="0.4", ls=":", lw=0.8)
ax.set_xticks(range(len(LABS))); ax.set_xticklabels(LABS)
ax.set_xlim(-0.3, len(LABS) - 0.7); ax.set_ylim(-4, 104); ax.set_ylabel("Accuracy (%)")
ax.set_xlabel("Needle distance from the end of the prompt (tokens)")
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.5), ncol=1, borderaxespad=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_report_eviction.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(f"{OUT}/fig_report_eviction.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig)
print(f"\nsaved fig_report_quant.(pdf|png) and fig_report_eviction.(pdf|png) to {OUT}")
