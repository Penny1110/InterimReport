import time
import numpy as np

T_STEPS   = 30
DT        = 0.1
LANES     = 3
ACTIONS   = 3
ROUNDS    = 5
BUDGET    = 159.5

def rollout_cost(seed_state, actions):
    x, v, lane = seed_state
    n = x.shape[0]
    traj = np.empty((T_STEPS, n, 2))
    xx, vv = x.copy(), v.copy()
    for t in range(T_STEPS):
        acc = (actions.astype(float) - 1.0) * 3.0
        vv = np.clip(vv + acc * DT, 0.0, 35.0)
        xx = xx + vv * DT
        traj[t, :, 0] = xx
        traj[t, :, 1] = lane * 3.5
    d = np.sqrt(((traj[:, :, None, :] - traj[:, None, :, :]) ** 2).sum(-1))
    iu = np.triu_indices(n, k=1)
    min_d = d[:, iu[0], iu[1]].min(axis=0)
    collide = (min_d < 2.0).sum()
    slow = np.abs(traj[-1, :, 0] - 0.0)
    return 1000.0 * collide + float(slow.sum())

def make_state(n, rng):
    x    = rng.uniform(0, 60, n)
    v    = rng.uniform(15, 30, n)
    lane = rng.integers(0, LANES, n).astype(float)
    return (x, v, lane)

def time_one_eval(n, reps=50):
    rng = np.random.default_rng(0)
    st  = make_state(n, rng)
    acts = rng.integers(0, ACTIONS, n)
    rollout_cost(st, acts)
    t0 = time.perf_counter()
    for _ in range(reps):
        rollout_cost(st, acts)
    return (time.perf_counter() - t0) / reps * 1000

print(f"{'N':>4} {'单次评估(ms)':>13} {'评估次数':>9} {'总决策(ms)':>12} {'超预算?':>8}")
print("-" * 54)
for n in (3, 6, 10, 20, 30, 50):
    per = time_one_eval(n)
    cnt = ROUNDS * n * ACTIONS
    total = per * cnt
    flag = "❌ 超" if total > BUDGET else "✅"
    print(f"{n:>4} {per:>13.4f} {cnt:>9,} {total:>12.1f} {flag:>8}")

per10 = time_one_eval(10)
n_star = BUDGET / (per10 * ROUNDS * ACTIONS)
print(f"\n按 N=10 的单次评估 ({per10:.4f} ms) 反解：N* ≈ {n_star:.1f} 辆车")
