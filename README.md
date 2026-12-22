# Dynamic Vehicle Routing with Graph RL and Uncertainty Estimation

A ready-meal kitchen sends **3 vans** to **20 customers** a day. Half of the orders are known in the
morning; the other half **appear during the day**. Every order has a time window; a van that arrives
after the deadline **loses the order** (and keeps the meal). Vans can refill at the kitchen. Traffic is
slower in **rush hours**, has **random delays**, and some roads are **riskier** (less predictable) than others.

We train a dispatcher with **PPO** that decides, every time a van becomes free, whether it drives to a
customer, returns to the kitchen to refill, or waits. Three policies are compared:

| # | Policy | What it sees |
|---|---|---|
| 1 | PPO + MLP | per-customer features, no graph, no uncertainty |
| 2 | PPO + GAT | graph attention over all customers with road features (expected travel time, distance) |
| 3 | PPO + GAT + uncertainty | as 2, plus per-road uncertainty from a 5-network ensemble (average predicted spread and disagreement) |

against two non-learning baselines that use the same information: **Nearest Neighbor** and **OR-Tools**
(re-planning whenever new orders appear).

See [REPORT.md](REPORT.md) for the short report with results, and [PROJECT.md](PROJECT.md) for the assignment.

## Project layout

```
src/        data.py           synthetic Solomon-style instances, traffic model, checks, Solomon text I/O
            env.py            batched, fully vectorised simulator (PyTorch, runs on GPU)
            env_reference.py  slow one-instance simulator used to check env.py
            models.py         MLP, GAT and GAT+uncertainty actor-critics (same decoder, ~140k parameters each)
            ppo.py            PPO with action masking, checkpoints, resume
            uncertainty.py    5-network ensemble for travel-time mean/variance + calibration
            baselines.py      Nearest Neighbor (batched) and OR-Tools re-planning (parallel CPU)
            storage.py        private Hugging Face dataset/checkpoint storage
            viz.py            plots and the demo animation
scripts/    generate_data.py  benchmark.py  train.py  train_all.py  evaluate.py  demo.py  make_notebooks.py
configs/    default.yaml      every setting (customers, vans, traffic, PPO, dataset sizes, ...)
tests/      simulator and dataset checks (pytest)
notebooks/  demo.ipynb  results.ipynb   (saved with outputs; they only import from src/)
results/    summary tables, figures, raw per-instance results, demo video
```

## Setup

```bash
pip install -r requirements.txt
python -m pytest -q tests        # 17 checks: dataset + vectorised simulator == reference simulator
```

## Reproduce

```bash
# 1. data (5% for quick tests, full = 100k train / 1k val / 500 test + 500 "more orders" test)
python scripts/generate_data.py --scale 0.05
python scripts/generate_data.py --scale 1 --upload     # --upload: private HF dataset repo

# 2. uncertainty ensemble (training instances only) + calibration report
python scripts/train.py --model uncertainty --data data/full

# 3. speed test on the GPU (fp32 / bf16 / torch.compile + a short learning check)
python scripts/benchmark.py --data data/full --learning-check bf16+compile

# 4. all 9 runs (3 models x 3 seeds) with a hard time budget; survives SSH disconnects,
#    checkpoints go to a private HF model repo; re-running resumes unfinished runs
nohup python scripts/train_all.py --minutes 100 --data data/full \
      --set ppo.total_updates=450 ppo.eval_every=25 ppo.ckpt_every=25 ppo.bf16=true ppo.compile=true \
      > runs/train_all.out 2>&1 &

# 5. evaluation on the same test days for every method, then the tables
python scripts/evaluate.py --data data/full --methods ortools --workers 10
python scripts/evaluate.py --data data/full --methods nn rl unc --ckpt best
python scripts/evaluate.py --summarize

# 6. notebooks (executed and saved with outputs) and the demo video
python scripts/make_notebooks.py
python scripts/demo.py --model gat_unc --ckpt checkpoints/demo/gat_unc.pt
```

Data and checkpoints are not stored in git. They live in private Hugging Face repos
(`dvrp-solomon-synthetic` dataset, `dvrp-graph-rl-checkpoints` model) and in the local `data/`,
`runs/` and `checkpoints/` folders.

## The simulator in one paragraph

Each environment in the batch makes one decision per step: the van that becomes free first chooses
*kitchen*, *customer j* or *wait*. A van never changes destination while driving. Actions are masked:
hidden, served or already-assigned customers, orders larger than the van's stock, and customers the van
is *expected* to reach late. Waiting is always allowed. Realised travel time =
distance × rush-hour factor × log-normal noise, where the noise is drawn from a hash of
(instance seed, road, time bucket) so **every method faces exactly the same traffic** on the same day.
Policies only see expected travel times; served/lost outcomes are revealed when the van arrives.
Reward: −1 per lost order, −0.001 per distance unit. New orders stop at minute 300; the kitchen closes
at minute 480 and vans drive back.

## Honest limitations

* The data is synthetic (Solomon-style layouts with our own traffic model); it does not prove real-world
  performance.
* The policies were trained with 20 customers and evaluated at 30 customers without retraining.
* OR-Tools plans with expected travel times at the moment of re-planning and a 0.5 s time limit per
  re-plan; a longer limit or a time-dependent model would make it stronger.

## Results at a glance

500 test days, same traffic for every method; PPO = mean ± std over 3 seeds. Full report: [REPORT.md](REPORT.md).

| Method | Served, normal day | Served, 30 customers | Served, worse traffic |
|---|---|---|---|
| Nearest Neighbor | 56.7% | 43.1% | 55.3% |
| OR-Tools re-planning | 85.8% | 73.7% | 81.3% |
| PPO + MLP | 87.4 ± 0.6% | 77.0 ± 0.3% | 83.3 ± 0.5% |
| **PPO + GAT** | **92.5 ± 0.2%** | **81.3 ± 0.1%** | **88.2 ± 0.4%** |
| PPO + GAT + uncertainty | 92.1 ± 0.1% | 80.9 ± 0.3% | 87.7 ± 0.2% |

The graph encoder gives the biggest gain; the uncertainty features did not improve service (slightly
fewer orders, slightly less distance). Demo video: [results/videos/demo.mp4](results/videos/demo.mp4).
