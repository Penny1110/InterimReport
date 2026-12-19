import time
import numpy as np

T, DT, LANES, ACTIONS, ROUNDS = 30, 0.1, 3, 3, 5


def rollout_cost(st, acts):
    x, v, lane = st
    n = x.shape[0]
    traj = np.empty((T, n, 2))
    xx, vv = x.copy(), v.copy()
    for t in range(T):
        acc = (acts.astype(float) - 1.0) * 3.0
        vv = np.clip(vv + acc * DT, 0.0, 35.0)
        xx = xx + vv * DT
        traj[t, :, 0] = xx
        traj[t, :, 1] = lane * 3.5
    d = np.sqrt(((traj[:, :, None, :] - traj[:, None, :, :]) ** 2).sum(-1))
    iu = np.triu_indices(n, k=1)
    collide = (d[:, iu[0], iu[1]].min(axis=0) < 2.0).sum()
    return 1000.0 * collide + float(np.abs(traj[-1, :, 0]).sum())


def measure_fast(n, reps=100):
    ts = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        st = (rng.uniform(0, 60, n),
              rng.uniform(15, 30, n),
              rng.integers(0, LANES, n).astype(float))
        a = rng.integers(0, ACTIONS, n)
        rollout_cost(st, a)
        t0 = time.perf_counter()
        for _ in range(reps):
            rollout_cost(st, a)
        ts.append((time.perf_counter() - t0) / reps * 1000)
    return float(np.median(ts))


print("车载 · 快速推演 · 博弈层（Level-k: 5 轮 × N 车 × 3 动作）")
print("-" * 56)
print(f"{'车数':>6} {'次数':>8} {'单次(ms)':>12} {'总时间(ms)':>14}")
print("-" * 56)
for n in (1, 10, 26):
    per = measure_fast(n)
    cnt = ROUNDS * n * ACTIONS
    print(f"{n:>6} {cnt:>8} {per:>12.3f} {per * cnt:>14.1f}")
print("-" * 56)
print("单次 = 3 个随机种子 × 100 遍，取中位数")
