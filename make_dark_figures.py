import time, numpy as np
import gymnasium as gym, highway_env
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

BG, INK, BODY, MUTED = "#05070F", "#EAF2FF", "#B4C3DA", "#69809C"
GRID, CYAN, AMBER, VIOLET, RED, GREEN = "#1B2740", "#22D3EE", "#F5A524", "#8B5CF6", "#F87171", "#34D399"
rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 8,
    "text.color": BODY, "axes.labelcolor": BODY, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.facecolor": BG, "figure.facecolor": BG,
    "savefig.facecolor": BG, "axes.unicode_minus": False,
})
def style(ax):
    ax.grid(True, which="both", ls=":", color=GRID, lw=.7, alpha=.85)
    for sp in ax.spines.values(): sp.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=7.5)

def foot(fig, t):
    fig.text(0.015, 0.015, t, fontsize=6.2, color=MUTED, family="Menlo")

T_STEPS, DT, LANES, ACT, ROUNDS, BUD = 30, 0.1, 3, 3, 5, 159.5
def rollout(st, a):
    x, v, lane = st; n = x.shape[0]
    tr = np.empty((T_STEPS, n, 2)); xx, vv = x.copy(), v.copy()
    for t in range(T_STEPS):
        acc = (a.astype(float) - 1.0) * 3.0
        vv = np.clip(vv + acc * DT, 0, 35); xx = xx + vv * DT
        tr[t, :, 0] = xx; tr[t, :, 1] = lane * 3.5
    d = np.sqrt(((tr[:, :, None, :] - tr[:, None, :, :]) ** 2).sum(-1))
    iu = np.triu_indices(n, k=1)
    return 1000.0 * (d[:, iu[0], iu[1]].min(axis=0) < 2.0).sum() + float(np.abs(tr[-1, :, 0]).sum())
def per_fast(n, reps=100):

    ts = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        st = (rng.uniform(0, 60, n), rng.uniform(15, 30, n), rng.integers(0, LANES, n).astype(float))
        a = rng.integers(0, ACT, n); rollout(st, a)
        t0 = time.perf_counter()
        for _ in range(reps): rollout(st, a)
        ts.append((time.perf_counter() - t0) / reps * 1000)
    return float(np.median(ts))

def measure_highway(n_vehicles, reps=30, seed=0):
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
    return actual, per_step * T_STEPS * 1000

_hn, _ht = [], []
for k in (1, 2, 3, 4, 6, 8):
    a_, roll = measure_highway(k)
    _hn.append(a_); _ht.append(roll * ROUNDS * a_ * ACT)
hi_n = np.array(_hn, float)
hi_t = np.array(_ht, float)
print("highway-env 实测:", list(zip(hi_n.astype(int).tolist(), np.round(_ht,1).tolist())))
fast_n = np.arange(1, 51)
fast_t = np.array([per_fast(n) * ROUNDS * n * ACT for n in fast_n])
def nstar(n, t):
    i = np.argmax(t > BUD)
    return n[i-1] + (BUD - t[i-1]) / (t[i] - t[i-1]) if i > 0 else n[0]
ns_h, ns_f = nstar(hi_n, hi_t), nstar(fast_n, fast_t)

fig, ax = plt.subplots(figsize=(7.6, 4.55), dpi=220)
ax.plot(hi_n, hi_t, "o-", color=AMBER, lw=2.0, ms=5, label="High-fidelity rollout (highway-env)")
ax.plot(fast_n, fast_t, "-", color=RED, lw=1.8, label="Fast kinematic rollout (numpy)")
ax.axhspan(20, 110, color=VIOLET, alpha=.14)
ax.axhline(90, color=VIOLET, ls="--", lw=1.3, label="Quantum estimate  20–110 ms")
ax.axhline(BUD, color=CYAN, ls="--", lw=1.4)
ax.text(1.15, BUD*1.16, "BUDGET 159.5 ms", color=CYAN, fontsize=7, family="Menlo", weight="bold")
for x, c in ((ns_h, AMBER), (ns_f, RED)):
    ax.axvline(x, color=c, ls=":", lw=1.2)
    ax.plot([x], [BUD], "X", ms=11, color=c)
ax.text(ns_h*0.93, 1.15e4, f"N* = {ns_h:.1f}", color=AMBER, fontsize=9, ha="right",
        va="top", weight="bold")
ax.text(ns_f*1.06, 1.15e4, f"N* = {ns_f:.0f}", color=RED, fontsize=9, ha="left",
        va="top", weight="bold")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, 50); ax.set_ylim(5, 3e4)
ax.set_xticks([1,2,3,5,10,20,50]); ax.set_xticklabels(["1","2","3","5","10","20","50"])
ax.set_xlabel("Vehicles on the highway  N", fontsize=8.5)
ax.set_ylabel("Decision latency  (ms, log)", fontsize=8.5)
style(ax)
lg = ax.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="#0A1120", edgecolor=GRID)
for t_ in lg.get_texts(): t_.set_color(BODY)
fig.tight_layout(rect=[0, .06, 1, 1]); foot(fig, "Decision model: 5 rounds × N × 3 actions.  Budget: COLA 2023, Table 1.")
fig.savefig("fig_nstar_dark.png", dpi=220); plt.close(fig)

K, DEPTH, SHOTS = 3, 20, 1000
N = np.arange(1, 31); Q = DEPTH*SHOTS
fig, ax = plt.subplots(figsize=(7.6, 4.55), dpi=220)
ax.plot(N, K**N, "-", color=RED, lw=2.2, label="Exact: enumerate K^N joint profiles")
ax.plot(N, 5*N*K, "-", color=GREEN, lw=2.2, label="Classical approx: iterative best response 5·N·K")
ax.plot(N, np.full_like(N, Q, float), "--", color=AMBER, lw=1.8, label="QAOA: depth 20 × 1000 shots")
ax.set_yscale("log"); ax.set_xlim(1, 30); ax.set_ylim(1, 1e15)
xc = np.log(Q)/np.log(K)
ax.axvline(xc, color=MUTED, ls=":", lw=1.1)
ax.annotate(f"N ≈ {xc:.0f}: below this,\nbrute force is cheaper", xy=(xc, Q), xytext=(2.0, 2e5),
            color=MUTED, fontsize=7, arrowprops=dict(arrowstyle="->", color=MUTED, lw=.9))
ax.annotate("classical approximation stays flat", xy=(22, 5*22*K), xytext=(11.5, 4),
            color=GREEN, fontsize=7, arrowprops=dict(arrowstyle="->", color=GREEN, lw=.9))
ax.set_xlabel("Vehicles  N", fontsize=8.5); ax.set_ylabel("Profiles to evaluate  (log)", fontsize=8.5)
style(ax)
lg = ax.legend(loc="upper left", fontsize=6.8, frameon=True, facecolor="#0A1120", edgecolor=GRID)
for t_ in lg.get_texts(): t_.set_color(BODY)
fig.tight_layout(rect=[0, .06, 1, 1]); foot(fig, "Pure combinatorics — no hardware assumptions.  K = 3 actions per vehicle.")
fig.savefig("fig_gamelayer_dark.png", dpi=220); plt.close(fig)

ns = list(range(1, 9))
par  = [11.4, 11.5, 11.7, 11.9, 12.1, 12.3, 12.5, 12.6]
lgcn = [43.0, 88.4, 133.8, 179.1, 238.2, 297.2, 326.7, 356.2]
fig, ax = plt.subplots(figsize=(7.6, 4.55), dpi=220)
ax.plot(ns, lgcn, "o-", color=RED, lw=2.0, ms=4.5, label="Older graph net (LGCN)")
ax.plot(ns, par,  "^-", color=GREEN, lw=2.2, ms=6.5, label="Modern parallel model (LTP-parallel)")
ax.axhline(BUD, color=CYAN, ls="--", lw=1.4)
ax.text(0.85, BUD*1.05, "BUDGET 159.5 ms", color=CYAN, ha="left", va="bottom",
        fontsize=7, family="Menlo", weight="bold")
ax.annotate("+44.7 ms per extra vehicle", xy=(6.3, 285), xytext=(1.5, 210),
            color=RED, fontsize=7.4, arrowprops=dict(arrowstyle="->", color=RED, lw=.9))
ax.annotate("+0.17 ms per extra vehicle", xy=(6.0, 12.45), xytext=(2.2, 17.0),
            color=GREEN, fontsize=7.4, arrowprops=dict(arrowstyle="->", color=GREEN, lw=.9))
ax.set_yscale("log"); ax.set_xlim(.7, 8.5); ax.set_ylim(8, 500); ax.set_xticks(ns)
ax.set_xlabel("Vehicles  n", fontsize=8.5); ax.set_ylabel("Prediction latency  (ms, log)", fontsize=8.5)
style(ax)
lg = ax.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="#0A1120", edgecolor=GRID)
for t_ in lg.get_texts(): t_.set_color(BODY)
fig.tight_layout(rect=[0, .06, 1, 1]); foot(fig, "LTP, CVPR 2022, Table 3 (RTX 3080; n = 1/4/8 measured, rest linear).")
fig.savefig("fig_scaling_dark.png", dpi=220); plt.close(fig)
print("saved fig_scaling_dark.png (2 lines only)")
