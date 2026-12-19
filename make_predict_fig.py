import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY="#14263F"; GREY="#667085"; TEAL="#1F8A8A"; RED="#B03A2E"
BLUE="#2F6F8F"; ORANGE="#D9772E"; GRID="#E4E8EE"

n  = [1, 4, 8]
lgcn = [43.0, 179.1, 356.2]
seq  = [11.4, 45.2, 92.0]
par  = [11.4, 11.9, 12.6]

fig, ax = plt.subplots(figsize=(7.6, 4.15), dpi=220)
ax.plot(n, lgcn, "o-", color=RED,  lw=2.0, ms=6, label="LGCN  ·  sequential")
ax.plot(n, seq,  "s--", color=GREY, lw=1.4, ms=5, label="LTP  ·  serial")
ax.plot(n, par,  "^-", color=TEAL, lw=2.4, ms=7, label="LTP  ·  parallel")
ax.axhline(159.5, color=RED, lw=1.5, ls="--", zorder=1)
ax.text(1.15, 172, "budget 159.5 ms", color=RED, fontsize=8.6, weight="bold")

ax.annotate("356 ms", xy=(8, 356.2), xytext=(6.1, 300),
            color=RED, fontsize=9, weight="bold")
ax.annotate("92 ms", xy=(8, 92.0), xytext=(6.05, 112),
            color=GREY, fontsize=8.6, weight="bold")
ax.annotate("12.6 ms", xy=(8, 12.6), xytext=(5.55, 16.4),
            color=TEAL, fontsize=9, weight="bold")
ax.annotate("+44.7 ms per vehicle", xy=(1.5, 305), color=RED, fontsize=8.2)
ax.annotate("+0.17 ms per vehicle", xy=(2.6, 14.2), color=TEAL, fontsize=8.2)

ax.set_yscale("log")
ax.set_xlim(0.6, 9.0); ax.set_ylim(8, 500)
ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
ax.set_yticks([10, 30, 100, 300])
ax.set_yticklabels(["10", "30", "100", "300"])
ax.set_xlabel("cars to predict,  n", fontsize=9.4, color=GREY, labelpad=6)
ax.set_ylabel("inference time  (ms, log)", fontsize=9.4, color=GREY, labelpad=6)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
ax.tick_params(colors=GREY, labelsize=8.4, length=3)
ax.grid(axis="y", color=GRID, lw=0.7)
ax.set_axisbelow(True)
lg = ax.legend(loc="lower right", fontsize=8.2, frameon=True,
               facecolor="white", edgecolor=GRID)
for t in lg.get_texts(): t.set_color(GREY)
fig.tight_layout(rect=[0, .02, 1, .95])
fig.text(0.012, 0.955, "PREDICTION  ·  SAME TASK, TWO STRUCTURES", color=TEAL,
         fontsize=8.4, weight="bold")
fig.text(0.012, 0.912, "measured points at n = 1 / 4 / 8  ·  LTP, CVPR 2022, Table 3",
         color=GREY, fontsize=7.4)
fig.savefig("figs_en/fig_predict_axis.png", dpi=220, facecolor="white")
print("saved figs_en/fig_predict_axis.png")
