import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS","Heiti TC","Songti SC"]
plt.rcParams["axes.unicode_minus"] = False

K        = 3
ITER     = 5
DEPTH    = 20
SHOTS    = 1000
Q_COST   = DEPTH * SHOTS

N = np.arange(1, 31)
exact = K ** N
approx = ITER * N * K
quantum = np.full_like(N, Q_COST, dtype=float)

fig, ax = plt.subplots(figsize=(9.8, 5.9), dpi=200)
ax.plot(N, exact,  "-",  color="#c0392b", lw=2.6, label="精确求解：枚举 K^N 种联合方案")
ax.plot(N, approx, "-",  color="#27ae60", lw=2.6, label="经典近似：迭代最佳响应 5·N·K")
ax.plot(N, quantum,"--", color="#af601a", lw=2.4, label=f"量子 QAOA：深度{DEPTH}×采样{SHOTS}")

ax.set_yscale("log"); ax.set_xlim(1, 30)
ax.set_ylim(1, 1e15)
ax.set_xlabel("场景中的车辆数  N", fontsize=12)
ax.set_ylabel("需要评估的方案数（对数轴）", fontsize=12)
ax.set_title("多车博弈：指数在哪一层，量子能省掉多少", fontsize=13.5, pad=13)
ax.grid(True, which="both", ls=":", alpha=0.4)
ax.legend(loc="upper left", fontsize=9.8, framealpha=0.95)

n_cross = np.log(Q_COST) / np.log(K)
ax.axvline(n_cross, color="#7f8c8d", ls=":", lw=1.5)
ax.annotate(f"N ≈ {n_cross:.1f}：在此之前\n暴力枚举反而更便宜",
            xy=(n_cross, Q_COST), xytext=(2.2, 4e5),
            fontsize=9, color="#5d6d7e",
            arrowprops=dict(arrowstyle="->", color="#5d6d7e", lw=1.2))

ax.annotate("经典近似全程贴着地面\nN=30 也只要 450 次评估",
            xy=(22, ITER*22*K), xytext=(12.6, 7.5),
            fontsize=9.2, color="#1e8449",
            arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.2))

fig.text(0.012, 0.015,
 "只计“需要评估的方案数”，不含单次评估耗时与硬件差异；K=3（左/直/右），迭代 5 轮，QAOA 深度 20、采样 1000。",
 fontsize=7.6, color="#666")
plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.savefig("game_layer.png", dpi=200, facecolor="white")
print("saved game_layer.png")
print("K^N 在 N=5,8,10,15,20 时 =", [K**n for n in (5,8,10,15,20)])
print("交点 N =", round(n_cross,2))
