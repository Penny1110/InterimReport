import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["font.size"] = 9
plt.rcParams["axes.linewidth"] = 0.8

n = [1, 4, 8]
lgcn = [43.0, 179.1, 356.2]
seq = [11.4, 45.2, 92.0]
par = [11.4, 11.9, 12.6]

fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=220)
ax.plot(n, lgcn, "o-", color="#B03A2E", lw=1.8, ms=5, label="LaneGCN")
ax.plot(n, seq, "s--", color="#888888", lw=1.4, ms=4.5, label="LTP (serial)")
ax.plot(n, par, "^-", color="#1F8A8A", lw=2.0, ms=6, label="LTP (parallel)")
ax.axhline(159.5, color="#B03A2E", ls=":", lw=1.3)
ax.text(1.05, 172, "budget 159.5 ms", color="#B03A2E", fontsize=8)
ax.annotate("356.2", xy=(8, 356.2), xytext=(6.0, 260), fontsize=8, color="#B03A2E")
ax.set_yscale("log")
ax.set_xlim(0.7, 9.0); ax.set_ylim(8, 500)
ax.set_xticks([1, 4, 8])
ax.set_xlabel("Number of agents, n")
ax.set_ylabel("Inference time (ms, log scale)")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
fig.tight_layout()
fig.savefig("report_figs/fig1_prediction.png")
plt.close(fig)

hi_n  = [2, 3, 4, 5, 7, 9]
hi_ms = [92.7, 177.8, 329.4, 547.5, 1355.6, 2500.2]
fast_n = [1, 10, 26, 50]
fast_ms = [2.0, 26.5, 152.0, 850.0]

fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=220)
ax.plot(hi_n, hi_ms, "o-", color="#D9772E", lw=1.8, ms=5, label="High-fidelity rollout")
ax.plot(fast_n, fast_ms, "o-", color="#2F6F8F", lw=1.8, ms=5, label="Fast rollout")
ax.axhline(159.5, color="#B03A2E", ls=":", lw=1.3)
ax.text(1.15, 175, "budget 159.5 ms", color="#B03A2E", fontsize=8)
ax.axvline(2.8, color="#D9772E", ls="--", lw=1.0)
ax.axvline(26, color="#2F6F8F", ls="--", lw=1.0)
ax.text(3.1, 2300, "N* $\\approx$ 2.8", color="#D9772E", fontsize=8.5)
ax.text(22, 2300, "N* $\\approx$ 26", color="#2F6F8F", fontsize=8.5, ha="right")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.85, 60); ax.set_ylim(1, 4000)
ax.set_xticks([1, 2, 3, 5, 10, 20, 30, 50]); ax.set_xticklabels(["1","2","3","5","10","20","30","50"])
ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels(["1","10","100","1000"])
ax.set_xlabel("Number of vehicles, N")
ax.set_ylabel("Decision latency (ms, log scale)")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
fig.tight_layout()
fig.savefig("report_figs/fig2_nstar.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.0, 3.0), dpi=220)
ax.axhspan(20, 110, color="#6B5B95", alpha=0.22)
ax.axhline(110, color="#6B5B95", lw=1.0); ax.axhline(20, color="#6B5B95", lw=1.0)
ax.axhline(159.5, color="#B03A2E", ls=":", lw=1.3)
ax.text(1.5, 62, "quantum estimate 20\u2013110 ms", color="#6B5B95", fontsize=8.5)
ax.text(1.5, 46, "flat in N (not measured)", color="#6B5B95", fontsize=8)
ax.text(1.5, 172, "budget 159.5 ms", color="#B03A2E", fontsize=8)
ax.set_xlim(0, 51); ax.set_ylim(0, 210)
ax.set_xlabel("Number of vehicles, N"); ax.set_ylabel("Latency (ms)")
ax.set_xticks([1, 10, 20, 30, 40, 50])
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig("report_figs/fig3_quantum.png")
plt.close(fig)

ns = [4, 5, 6, 7, 8]
exact = [8, 16, 24, 40, 56]
approx = [8, 16, 36, 40, 60]

fig, ax = plt.subplots(figsize=(6.0, 3.0), dpi=220)
x = np.arange(len(ns)); w = 0.38
ax.bar(x - w/2, exact, w, color="#777777", label="Exact (all $3^N$ profiles)")
ax.bar(x + w/2, approx, w, color="#1F8A8A", label="Approximate (5 rounds)")
for i, (e, a) in enumerate(zip(exact, approx)):
    if a != e:
        ax.text(i, max(e, a) + 2, f"+{(a-e)/e*100:.0f}%", ha="center", fontsize=8, color="#B03A2E")
ax.set_xticks(x); ax.set_xticklabels([str(v) for v in ns])
ax.set_xlabel("Number of vehicles, N"); ax.set_ylabel("Cost (lower is better)")
ax.set_ylim(0, 72)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig("report_figs/fig4_gap.png")
plt.close(fig)
print("4 figures done")
