import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

GREY="#667085"; TEAL="#1F8A8A"; RED="#B03A2E"; ORANGE="#D9772E"; BLUE="#2F6F8F"; GRID="#E4E8EE"

hi_n   = [2, 3, 4, 5, 7, 9]
hi_ms  = [92.7, 177.8, 329.4, 547.5, 1355.6, 2500.2]
fast_n = [1, 10, 26, 50]
fast_ms= [1.9, 25.4, 152.0, 850.0]

fig, ax = plt.subplots(figsize=(7.6, 4.15), dpi=220)
ax.plot(hi_n, hi_ms, "o-", color=ORANGE, lw=2.2, ms=6, label="High-fidelity rollout")
ax.plot(fast_n, fast_ms, "o-", color=BLUE, lw=2.2, ms=6, label="Fast rollout")
ax.axhline(159.5, color=RED, lw=1.5, ls="--", zorder=1)
ax.text(1.3, 172, "budget 159.5 ms", color=RED, fontsize=8.6, weight="bold")

for x, col in ((2.8, ORANGE), (26, BLUE)):
    ax.axvline(x, color=col, lw=1.2, ls=":", zorder=1)
ax.text(2.95, 2600, "N* \u2248 2.8", color=ORANGE, fontsize=10, weight="bold")
ax.text(2.95, 1750, "high-fidelity", color=ORANGE, fontsize=8)
ax.text(24.2, 2600, "N* \u2248 26", color=BLUE, fontsize=10, weight="bold", ha="right")
ax.text(24.2, 1750, "fast", color=BLUE, fontsize=8, ha="right")

ax.annotate("178 ms at N = 3", xy=(3, 177.8), xytext=(3.30, 56), color=ORANGE, fontsize=8.4)
ax.annotate("152 ms at N = 26", xy=(26, 152.0), xytext=(23.0, 330), color=BLUE, fontsize=8.4, ha="right")

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.85, 60); ax.set_ylim(1, 4000)
ax.set_xticks([1, 2, 3, 5, 10, 20, 30, 50])
ax.set_xticklabels(["1", "2", "3", "5", "10", "20", "30", "50"])
ax.set_yticks([1, 10, 100, 1000])
ax.set_yticklabels(["1", "10", "100", "1000"])
ax.set_xlabel("cars in the scene,  N", fontsize=9.4, color=GREY, labelpad=6)
ax.set_ylabel("planning latency  (ms, log)", fontsize=9.4, color=GREY, labelpad=6)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
ax.tick_params(colors=GREY, labelsize=8.4, length=3)
ax.grid(axis="y", color=GRID, lw=0.7)
ax.set_axisbelow(True)
lg = ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", edgecolor=GRID)
for t in lg.get_texts(): t.set_color(GREY)
fig.tight_layout(rect=[0, .02, 1, .95])
fig.text(0.012, 0.955, "DECISION LAYER  \u00b7  N* = FIRST BUDGET CROSSING", color=TEAL,
         fontsize=8.4, weight="bold")

fig.savefig("figs_en/fig_nstar_nq.png", dpi=220, facecolor="white")
print("saved figs_en/fig_nstar_nq.png")
