import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY="#14263F"; GREY="#667085"; TEAL="#1F8A8A"; PURPLE="#6B5B95"
RED="#B03A2E"; ORANGE="#D9772E"; BLUE="#2F6F8F"; GRID="#E4E8EE"

fig, ax = plt.subplots(figsize=(7.6, 4.15), dpi=220)
N = np.arange(1, 51)

ax.axhspan(20, 110, color=PURPLE, alpha=0.16, zorder=1)
ax.axhline(20,  color=PURPLE, lw=1.2, ls="-",  zorder=2)
ax.axhline(110, color=PURPLE, lw=1.2, ls="-",  zorder=2)
ax.axhline(159.5, color=RED, lw=1.6, ls="--", zorder=3)

ax.text(1.6, 62, "quantum estimate  20–110 ms", color=PURPLE, fontsize=9.5,
        weight="bold", va="center")
ax.text(1.6, 48, "flat in N  ·  not measured", color=PURPLE, fontsize=8.2, va="center")
ax.text(48.4, 166, "budget 159.5 ms", color=RED, fontsize=9, weight="bold", ha="right")
ax.text(48.4, 124, "stays inside for every N", color=TEAL, fontsize=8.6, ha="right")

ax.set_xlim(0, 51); ax.set_ylim(0, 210)
ax.set_xticks([1,5,10,20,30,40,50])
ax.set_yticks([0,50,100,150,200])
ax.set_xlabel("cars in the scene,  N", fontsize=9.4, color=GREY, labelpad=6)
ax.set_ylabel("planning latency  (ms)", fontsize=9.4, color=GREY, labelpad=6)
for sp in ("top","right"): ax.spines[sp].set_visible(False)
for sp in ("left","bottom"): ax.spines[sp].set_color(GRID)
ax.tick_params(colors=GREY, labelsize=8.4, length=3)
ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
ax.set_axisbelow(True)
fig.tight_layout(rect=[0,.02,1,.95])
fig.text(0.012, 0.955, "QUANTUM CANDIDATE  ·  FLAT IN N", color=TEAL,
         fontsize=8.4, weight="bold")
fig.savefig("figs_en/fig_quantum.png", dpi=220, facecolor="white")
print("saved figs_en/fig_quantum.png")
