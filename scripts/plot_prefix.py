import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = sys.argv[1]; S = f"{R}/results/serving"
ON, OFF, TXT, TXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2})
rates = ["1", "2", "4", "6", "8", "12", "inf"]; x = range(len(rates))
data = {t: [json.load(open(f"{S}/v3_prefix_{t}/rate_{r}.json")) for r in rates] for t in ("on", "off")}
panels = [("Throughput", "Completed requests / s", "request_throughput", 1, None),
          ("Goodput (TTFT < 1 s, TPOT < 50 ms)", "Requests / s within SLO", "request_goodput", 1, None),
          ("Median TTFT", "Seconds", "median_ttft_ms", 1000, 1)]
fig, axs = plt.subplots(1, 3, figsize=(13, 4))
for ax, (title, yl, key, div, slo) in zip(axs, panels):
    for t, c in (("on", ON), ("off", OFF)):
        ax.plot(x, [d[key] / div for d in data[t]], color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=f"Prefix caching {t}")
    if slo: ax.axhline(slo, color=TXT2, lw=1, ls="--")
    ax.set_title(title, loc="left", color=TXT, fontsize=11, fontweight="bold"); ax.set_ylabel(yl); ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_xticks(list(x)); ax.set_xticklabels([r if r != "inf" else "all\nat once" for r in rates], fontsize=9)
    ax.set_xlabel("Offered load (requests / s)")
axs[0].legend(frameon=False, fontsize=9, loc="upper left")
fig.suptitle("Shared 1,024-token prefix + 128-384 unique input tokens, Qwen2.5-7B FP16, 1x A40", x=0.01, ha="left", color=TXT, fontsize=12)
fig.tight_layout(); fig.savefig(f"{R}/figures/prefix_caching.png", dpi=160)
for i, r in enumerate(rates):
    a, b = data["off"][i], data["on"][i]
    print(r, *[f"{k}: {a[k]:.2f}/{b[k]:.2f}" for k in ("request_throughput", "request_goodput", "median_ttft_ms", "median_tpot_ms")])
