import json, sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
B = sys.argv[1]
fp = json.load(open(f"{B}/results/exp2_batch_sweep.json"))
q = json.load(open(f"{B}/results/exp3_awq_sweep.json"))
C1, C2, TXT, TXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
bs = [r["batch"] for r in fp]
plt.rcParams.update({"font.size": 11, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2})
def base(ax, ylabel, title):
    ax.set_xscale("log", base=2); ax.set_xticks(bs); ax.set_xticklabels(bs)
    ax.set_xlabel("Batch size (concurrent requests)"); ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=TXT, fontsize=12, fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
def lines(ax, key):
    for data, c, name in ((fp, C1, "FP16"), (q, C2, "AWQ INT4")):
        y = [r[key] for r in data]
        ax.plot(bs, y, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=name)
    ax.legend(frameon=False, loc="best")
# 1 per-user
fig, ax = plt.subplots(figsize=(7.5, 4.2))
lines(ax, "per_user_tok_s")
ax.axhline(30, color=TXT2, lw=1, ls="--"); ax.text(1, 25, "30 tok/s SLO", color=TXT2, fontsize=9)
base(ax, "Per-request decode speed (tok/s)", "Per-request speed vs batch size (Qwen2.5-7B, 1x A40)")
ax.set_ylim(0, 120); fig.tight_layout(); fig.savefig(f"{B}/figures/per_user_speed.png", dpi=160)
# 2 total
fig, ax = plt.subplots(figsize=(7.5, 4.2))
lines(ax, "total_tok_s")
base(ax, "Total output throughput (tok/s)", "Total throughput vs batch size (Qwen2.5-7B, 1x A40)")
ax.set_ylim(0, 6000); fig.tight_layout(); fig.savefig(f"{B}/figures/total_throughput.png", dpi=160)
# 3 speedup
fig, ax = plt.subplots(figsize=(7.5, 4.2))
sp = [b["total_tok_s"] / a["total_tok_s"] for a, b in zip(fp, q)]
ax.plot(bs, sp, color=C1, lw=2, marker="o", ms=6, mec="white", mew=1.5)
for x, y in zip(bs, sp):
    if x in (1, 32, 64, 128, 256): ax.annotate(f"{y:.2f}x", (x, y), xytext=(0, 9), textcoords="offset points", ha="center", color=TXT, fontsize=9)
ax.axhline(1, color=TXT2, lw=1, ls="--")
base(ax, "INT4 / FP16 throughput", "INT4 speedup shrinks as batch grows")
ax.set_ylim(0, 3.6); fig.tight_layout(); fig.savefig(f"{B}/figures/int4_speedup.png", dpi=160)
print([round(s,2) for s in sp])
