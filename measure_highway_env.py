import time
import gymnasium as gym
import highway_env

BUDGET, ROUNDS, ACTIONS, STEPS, REPS = 159.5, 5, 3, 30, 40

def measure(n_vehicles, seed=0):
    cfg = {"vehicles_count": n_vehicles, "duration": 300,
           "simulation_frequency": 5, "policy_frequency": 5}
    env = gym.make("highway-v0", render_mode=None, config=cfg)
    env.reset(seed=seed)
    sim = env.unwrapped
    actual = len(sim.road.vehicles)
    sim._simulate(None)
    t0 = time.perf_counter()
    for _ in range(REPS):
        sim._simulate(None)
    per_step = (time.perf_counter() - t0) / REPS
    env.close()
    return actual, per_step

print(f"highway-env 实测 · 推演步数 = {STEPS} · 重复 {REPS} 次")
print("-" * 68)
print(f"{'实际车数':>8} {'单步(ms)':>11} {'一次推演(ms)':>14} {'总决策(ms)':>13} {'超预算':>7}")
print("-" * 68)

rows = []
for n in (1, 2, 3, 4, 5, 7, 9):
    actual, step = measure(n)
    roll  = step * STEPS * 1000
    total = roll * ROUNDS * actual * ACTIONS
    rows.append((actual, roll, total))
    print(f"{actual:>8} {step*1000:>11.3f} {roll:>14.2f} {total:>13.1f} {'YES' if total > BUDGET else '-':>7}")

for i in range(1, len(rows)):
    if rows[i][2] > BUDGET >= rows[i-1][2]:
        a, ta = rows[i-1][0], rows[i-1][2]
        b, tb = rows[i][0], rows[i][2]
        print(f"\n=> N* ≈ {a + (BUDGET-ta)/(tb-ta)*(b-a):.1f} 辆车（预算 {BUDGET} ms）")
        break
