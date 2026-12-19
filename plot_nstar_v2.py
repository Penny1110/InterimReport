import time
import numpy as np
import gymnasium as gym
import highway_env
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC", "Songti SC"]
plt.rcParams["axes.unicode_minus"] = False

BUDGET, ROUNDS, ACTIONS, STEPS = 159.5, 5, 3, 30

def measure_highway(n_vehicles, reps=40, seed=0):
    cfg = {"vehicles_count": n_vehicles, "duration": 300,
           "simulation_frequency": 5, "policy_frequency": 5}
    env = gym.make("highway-v0", render_mode=None, config=cfg)
    env.reset(seed=seed)
    sim = env.unwrapped
    actual = len(sim.road.vehicles)
    sim._simulate(None)
    t0 = time.perf_counter()
    for _ in range(reps):
        sim._simulate(None)
    per_step = (time.perf_counter() - t0) / reps
    env.close()
    return actual, per_step * STEPS * 1000

T, DT, LANES = STEPS, 0.1, 3
def rollout_cost(st, acts):
    x, v, lane = st; n = x.shape[0]
    traj = np.empty((T, n, 2)); xx, vv = x.copy(), v.copy()
    for t in range(T):
        acc = (acts.astype(float) - 1.0) * 3.0
        vv = np.clip(vv + acc * DT, 0.0, 35.0); xx = xx + vv * DT
        traj[t, :, 0] = xx; traj[t, :, 1] = lane * 3.5
    d = np.sqrt(((traj[:, :, None, :] - traj[:, None, :, :]) ** 2).sum(-1))
    iu = np.triu_indices(n, k=1)
    return 1000.0 * (d[:, iu[0], iu[1]].min(axis=0) < 2.0).sum() + float(np.abs(traj[-1, :, 0]).sum())

def measure_fast(n, reps=100):
    ts = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        st = (rng.uniform(0, 60, n), rng.uniform(15, 30, n),
              rng.integers(0, LANES, n).astype(float))
        a = rng.integers(0, ACTIONS, n)
        rollout_cost(st, a)
        t0 = time.perf_counter()
        for _ in range(reps):
            rollout_cost(st, a)
        ts.append((time.perf_counter() - t0) / reps * 1000)
    return float(np.median(ts))

def nstar(n, total):
    i = np.argmax(total > BUDGET)
    if i == 0: return float(n[0])
    return n[i-1] + (BUDGET - total[i-1]) / (total[i] - total[i-1])

print("── 实测中 ──")
hi_n, hi_tot = [], []
for k in (1, 2, 3, 4, 5, 7, 9):
    actual, roll = measure_highway(k)
    hi_n.append(actual); hi_tot.append(roll * ROUNDS * actual * ACTIONS)
    print(f"  highway-env  N={actual:>2}  一次推演 {roll:>6.2f} ms  总决策 {hi_tot[-1]:>8.1f} ms")

fast_n = np.arange(1, 51)
fast_tot = np.array([measure_fast(n) * ROUNDS * n * ACTIONS for n in fast_n])
hi_n, hi_tot = np.array(hi_n, float), np.array(hi_tot, float)
print(f"  numpy 快速推演  N=1..50 完成（N=50 时总决策 {fast_tot[-1]:.0f} ms）")

ns_h, ns_f = nstar(hi_n, hi_tot), nstar(fast_n, fast_tot)
print(f"\n=> N* 高保真 ≈ {ns_h:.1f}   N* 快速 ≈ {ns_f:.1f}")

fig, ax = plt.subplots(figsize=(9.8, 6.0), dpi=200)
ax.plot(hi_n, hi_tot, "o-", color="#d35400", lw=2.6, ms=7, label="高保真推演（highway-env 实测）")
ax.plot(fast_n, fast_tot, "-", color="#c0392b", lw=2.2, label="快速运动学推演（numpy 实测）")
ax.axhspan(20, 110, color="#6c3483", alpha=0.13)
ax.axhline(90, color="#6c3483", ls="--", lw=1.6, label="量子估算区间 20–110 ms")
ax.axhline(BUDGET, color="#8e0000", ls="--", lw=2)
ax.text(1.3, BUDGET*1.15, "预算 159.5 ms", color="#8e0000", fontsize=9.5)

for x, lab, col in [(ns_h, f"N* ≈ {ns_h:.1f}", "#d35400"), (ns_f, f"N* ≈ {ns_f:.0f}", "#c0392b")]:
    ax.axvline(x, color=col, ls=":", lw=1.8)
    ax.plot([x], [BUDGET], "X", ms=13, color=col, zorder=5)

ax.annotate(f"高保真：{ns_h:.1f} 辆车就撞线", xy=(ns_h, BUDGET), xytext=(4.6, 18),
            fontsize=10, color="#a04000", arrowprops=dict(arrowstyle="->", color="#a04000", lw=1.4))
ax.annotate(f"快速推演：撑到 {ns_f:.0f} 辆", xy=(ns_f, BUDGET), xytext=(27, 38),
            fontsize=10, color="#922b21", arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.4))

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1, 50); ax.set_ylim(5, 30000)
ax.set_xticks([1,2,3,5,10,20,50]); ax.set_xticklabels(["1","2","3","5","10","20","50"])
ax.set_xlabel("高速公路上的车辆数  N", fontsize=12)
ax.set_ylabel("完成一次博弈决策的耗时 (ms，对数轴)", fontsize=12)
ax.set_title("同一个问题，两种推演精度，两个 N*", fontsize=13.5, pad=13)
ax.grid(True, which="both", ls=":", alpha=0.4)
ax.legend(loc="lower right", fontsize=9.3, framealpha=0.95)

fig.text(0.012, 0.015,
 "决策模型：5 轮迭代最佳响应 × N 车 × 3 动作。预算 159.5 ms 来自 COLA (2023) Table 1。", fontsize=7.6, color="#666")
fig.text(0.012, 0.041,
 "两条曲线均由本脚本现场实测；橙线用 highway-env 1.12.1，红线为运动学推演。量子为估算，非实测。", fontsize=7.6, color="#666")
plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig("nstar_v2.png", dpi=200, facecolor="white")
print("saved nstar_v2.png")
