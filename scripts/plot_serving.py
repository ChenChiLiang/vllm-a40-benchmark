import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = sys.argv[1]; S = f"{R}/results/serving"
C1, C2, TXT, TXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2})
def load(tag, r): return json.load(open(f"{S}/{tag}/rate_{r}.json"))
def style(ax, title=None, ylabel=None):
    if title: ax.set_title(title, loc="left", color=TXT, fontsize=11, fontweight="bold")
    if ylabel: ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
# --- Exp4: load sweep
rates = ["1", "2", "4", "6", "8", "12", "16", "inf"]; xl = [r if r != "inf" else "all\nat once" for r in rates]
d = [load("v3_default", r) for r in rates]; x = range(len(rates))
fig, axs = plt.subplots(1, 3, figsize=(13, 4))
ax = axs[0]
ax.plot(x, [e["request_throughput"] for e in d], color=C1, lw=2, marker="o", ms=6, mec="white", mew=1.5, label="Throughput")
ax.plot(x, [e["request_goodput"] for e in d], color=C2, lw=2, marker="o", ms=6, mec="white", mew=1.5, label="Goodput (TTFT<1s, TPOT<50ms)")
ax.legend(frameon=False, fontsize=9, loc="center right"); style(ax, "Throughput vs goodput", "Completed requests / s")
ax = axs[1]
ax.plot(x, [e["median_ttft_ms"] / 1000 for e in d], color=C1, lw=2, marker="o", ms=6, mec="white", mew=1.5)
ax.axhline(1, color=TXT2, lw=1, ls="--"); style(ax, "Median TTFT (queueing)", "Seconds")
ax = axs[2]
ax.plot(x, [e["median_tpot_ms"] for e in d], color=C1, lw=2, marker="o", ms=6, mec="white", mew=1.5)
ax.axhline(50, color=TXT2, lw=1, ls="--"); style(ax, "Median TPOT", "ms per output token")
for ax in axs: ax.set_xticks(list(x)); ax.set_xticklabels(xl, fontsize=9); ax.set_xlabel("Offered load (requests / s)")
fig.suptitle("Online serving, Qwen2.5-7B FP16, 1x A40 (input 512-1536, output 128-384 tokens)", x=0.01, ha="left", color=TXT, fontsize=12)
fig.tight_layout(); fig.savefig(f"{R}/figures/serving_load_sweep.png", dpi=160)
# --- Exp5: chunk budget
mbts = ["256", "1024", "2048", "8192"]
panels = [("Median TTFT @ 2 req/s", "ms", lambda m: load(f"v3_mbt{m}", "2")["median_ttft_ms"], "{:.0f}"),
          ("p99 inter-token stall @ 4 req/s", "ms", lambda m: load(f"v3_mbt{m}", "4")["p99_itl_ms"], "{:.0f}"),
          ("Max throughput (8 req/s offered)", "requests / s", lambda m: load(f"v3_mbt{m}", "8")["request_throughput"], "{:.1f}")]
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (t, yl, f, fmt) in zip(axs, panels):
    v = [f(m) for m in mbts]
    bars = ax.bar(mbts, v, color=C1, width=0.6)
    for b, val in zip(bars, v): ax.annotate(fmt.format(val), (b.get_x() + b.get_width() / 2, val), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, color=TXT)
    ax.set_xlabel("max_num_batched_tokens"); style(ax, t, yl); ax.set_ylim(0, max(v) * 1.18)
fig.suptitle("Chunked prefill budget trade-off (lower is better for the first two, higher for the third)", x=0.01, ha="left", color=TXT, fontsize=12)
fig.tight_layout(); fig.savefig(f"{R}/figures/chunked_prefill_tradeoff.png", dpi=160)
