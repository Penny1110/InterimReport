import itertools, random

LANES = 3
COLLIDE_PEN = 8
DEVIATE_PEN = 2
ROUNDS      = 5

def cost(profile, pref):
    n = len(profile)
    collide = sum(1 for i in range(n) for j in range(i+1, n) if profile[i] == profile[j])
    deviate = sum(abs(profile[i] - pref[i]) for i in range(n))
    return COLLIDE_PEN * collide + DEVIATE_PEN * deviate

def solve_exact(pref):
    n = len(pref); best, cnt = None, 0
    for p in itertools.product(range(LANES), repeat=n):
        cnt += 1
        c = cost(p, pref)
        if best is None or c < best: best = c
    return best, cnt

def solve_ibr(pref, rounds=ROUNDS):
    n = len(pref)
    profile = [0] * n
    cnt = 0
    for _ in range(rounds):
        for i in range(n):
            best_lane, best_c = profile[i], None
            for l in range(LANES):
                trial = profile.copy(); trial[i] = l
                cnt += 1
                c = cost(trial, pref)
                if best_c is None or c < best_c: best_c, best_lane = c, l
            profile[i] = best_lane
    return cost(profile, pref), cnt, profile

print(f"{'N':>3} {'精确代价':>9} {'枚举次数':>10} {'近似代价':>9} {'评估次数':>9} {'质量差':>8} {'省了':>8}")
print("-" * 66)
for n in range(3, 9):
    pref = [i % LANES for i in range(n)]
    ce, ke = solve_exact(pref)
    ca, ka, prof = solve_ibr(pref)
    gap = (ca - ce) / max(ce, 1) * 100
    print(f"{n:>3} {ce:>9} {ke:>10,} {ca:>9} {ka:>9,} {gap:>7.1f}% {ke/ka:>7.0f}×")
