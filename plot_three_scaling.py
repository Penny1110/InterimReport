import time, numpy as np, pennylane as qml
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS","Heiti TC","Songti SC"]
plt.rcParams["axes.unicode_minus"] = False

BUDGET, LOG2K = 159.5, np.log2(6)

def qbench(nq, reps=3):
    dev = qml.device("default.qubit", wires=nq)
    @qml.qnode(dev)
    def c(x):
        for i in range(nq): qml.RY(x[i%len(x)], wires=i)
        for i in range(nq): qml.CNOT(wires=[i,(i+1)%nq])
        for i in range(nq): qml.RY(x[i%len(x)], wires=i)
        return qml.expval(qml.PauliZ(0))
    x = np.linspace(.1,.9,nq); c(x)
    ts=[]
    for _ in range(reps):
        t=time.perf_counter(); c(x); ts.append((time.perf_counter()-t)*1000)
    return float(np.median(ts))

ns = list(range(1,9))
qbits = [int(np.ceil(n*LOG2K)) for n in ns]
qt = [qbench(q) for q in qbits]
print("qubits:", qbits); print("ms:", [round(v,1) for v in qt])

classical_par = [11.4,11.5,11.7,11.9,12.1,12.3,12.5,12.6]
lgcn = [43.0,88.4,133.8,179.1,238.2,297.2,326.7,356.2]

fig, ax = plt.subplots(figsize=(9.6, 6.0), dpi=200)
ax.plot(ns, lgcn, "o-", color="#c0392b", lw=2.2, ms=5.5, label="老旧图网络（LGCN）")
ax.plot(ns, classical_par, "^-", color="#27ae60", lw=2.4, ms=7, label="现代并行模型（LTP 并行）")
ax.plot(ns, qt, "s--", color="#6c3483", lw=2.2, ms=5.5, label="量子模拟器（n·log₂6 比特）")

ax.axhline(BUDGET, color="#8e0000", ls="--", lw=2)
ax.text(8.35, BUDGET*1.15, "预算 159.5 ms", color="#8e0000", ha="right", fontsize=10)
ax.set_yscale("log"); ax.set_xlim(0.7,8.5); ax.set_ylim(2.0,4000)
ax.set_xticks(ns)
ax.set_xlabel("同时预测的车辆数  n", fontsize=12)
ax.set_ylabel("单帧延迟 (ms，对数轴)", fontsize=12)
ax.set_title("三条曲线，三种增长方式：线性 / 平坦 / 指数", fontsize=13.5, pad=14)
ax.grid(True, which="both", ls=":", alpha=0.4)
ax.legend(loc="upper left", fontsize=10, framealpha=0.95)

ax.annotate("并行化：几乎不变\n11.4 → 12.6 ms", xy=(3.6,12.3), xytext=(1.15,17.5),
            fontsize=9, color="#1e8449", arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.2))
ax.annotate(f"6 辆之后指数爆炸\n{qbits[-1]} 比特 = {qt[-1]:.0f} ms", xy=(8,qt[-1]), xytext=(4.6,1100),
            fontsize=9.5, color="#5b2c6f", arrowprops=dict(arrowstyle="->", color="#5b2c6f", lw=1.3))

fig.text(0.012,0.012,
 "车载：LTP, CVPR 2022, Table 3（RTX 3080；n=1/4/8 实测，其余线性内插）。预算：COLA 2023, Table 1。",
 fontsize=7.4, color="#666")
fig.text(0.012,0.038,
 "量子：本机 PennyLane default.qubit 实测；比特数 = n·log₂6（K=6）；同规模玩具电路，非完整模型、非真机。",
 fontsize=7.4, color="#666")
plt.tight_layout(rect=[0,0.06,1,1])
plt.savefig("three_scaling.png", dpi=200, facecolor="white")
print("saved three_scaling.png")
