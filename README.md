# Onboard compute ceiling — the N* study

Code and figures for the section "The model" of the COMP 4610SEF project
*A Quantum-Inspired Game-Theoretic Framework: Long-Horizon Multi-Agent
Trajectory Forecasting and Interaction-Aware Decision-Making for Autonomous Driving*.

It answers one question: **how many surrounding vehicles can an onboard
planner handle before one decision no longer fits the latency budget?**

## What is here

### Used in the report (Sections 3–5)

| file | what it does |
|---|---|
| `derive_budget.py` | derives the 159.5 ms latency budget from the stopping-distance condition `tau = (d - v^2/2a)/v` |
| `measure_eval_cost.py` | measures one **fast** (kinematic) rollout and computes T(N) |
| `measure_highway_env.py` | measures one **high-fidelity** rollout inside highway-env (IDM + MOBIL) |
| `plot_nstar_v2.py` | the two-rollout N* chart |
| `table_onboard_fast.py` | prints the fast-rollout table (N = 1 / 10 / 26) |
| `toy_game.py` | exact (all 3^N profiles) vs approximate (5 rounds of best response) comparison |
| `game_layer_complexity.py` | the 3^N combinatorial-growth curve |
| `make_report_figs.py` | regenerates the four report figures in `figures/` (Figure 1–4) |

### Used only for the slides

| file | what it does |
|---|---|
| `plot_three_scaling.py` | the three-growth-pattern chart |
| `make_dark_figures.py` | the dark-theme versions used on the slides |
| `make_predict_fig.py`, `make_nstar_nq.py`, `make_quantum_fig.py` | the three light-theme charts used in the group presentation |

## How to run

```bash
pip install -r requirements.txt
python derive_budget.py          # 159.5 ms budget
python measure_highway_env.py    # high-fidelity rollout timing  -> N* ~ 2.8
python measure_eval_cost.py      # fast rollout timing          -> N* ~ 26
python toy_game.py               # exact vs approximate cost
python make_report_figs.py       # regenerates figures/fig1..fig4
```

`measure_highway_env.py` and `plot_nstar_v2.py` need `highway-env`;
`plot_three_scaling.py` additionally needs `pennylane`.

## Data sources

* Latency budget 159.5 ms — COLA, Liu, Wang & Zhao (2023), Table 1
  (occluded cut-in: 25 km/h, 3.9 m usable distance).
* Prediction latencies 43.0 / 179.1 / 356.2 ms (LaneGCN) and
  11.4 / 11.9 / 12.6 ms (LTP parallel) — Wang et al. (2022), CVPR, Table 3,
  measured on an RTX 3080. These are cited, not re-measured here.
* IDM (Treiber et al., 2000) and MOBIL (Kesting et al., 2007) come with
  highway-env.

## Key numbers

| quantity | value |
|---|---|
| latency budget | 159.5 ms |
| rollouts per decision (Level-k, k = 5, 3 actions) | 15 N |
| high-fidelity rollout | ~4 ms  -> N* ~ 2.8 |
| fast rollout | ~0.14 ms -> N* ~ 26 |
| quantum estimate (QAOA on a QUBO, 2N qubits) | 20–110 ms, flat in N, **not measured** |
