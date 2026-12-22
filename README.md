# Dynamic Vehicle Routing with Graph RL and Uncertainty Estimation

Undergraduate research project: **Graph Neural Networks + Reinforcement Learning** for dispatching a
small delivery fleet when orders keep arriving during the day and traffic is uncertain.

**Main result:** a PPO dispatcher with a graph-attention encoder serves **92.5%** of orders on unseen
test days. That compares with **85.8%** for OR-Tools re-planning and **56.7%** for Nearest Neighbor, and the
GAT stays ahead on harder days with more orders and with heavier traffic. The graph encoder is what makes
the difference (+5 points over an MLP of the same size). Adding travel-time uncertainty features did
**not** improve service further.

[Short report](REPORT.md) · [Project guide](GUIDE.md) · [Demo notebook](notebooks/demo.ipynb) · [Results notebook](notebooks/results.ipynb)
· [Demo video](results/videos/demo.mp4) · [Assignment](PROJECT.md)

---

## Contents

1. [The problem](#1-the-problem)
2. [Pipeline](#2-pipeline)
3. [Dataset](#3-dataset)
4. [Simulator](#4-simulator)
5. [Methods](#5-methods)
6. [Training](#6-training)
7. [Results](#7-results)
8. [Demo](#8-demo)
9. [Project layout](#9-project-layout)
10. [How to reproduce](#10-how-to-reproduce)
11. [Limitations](#11-limitations)

---

## 1. The problem

A kitchen delivers identical ready meals with **3 vans** to **20 customers** per day.

| Rule | Value |
|---|---|
| Orders known at the start (08:00) | 50% |
| Orders that appear during the day | 50%, until minute 300 (13:00) |
| Time windows | 60–150 min wide. Early vans wait. A van arriving **after the deadline loses the order** and keeps the meal |
| Van capacity | 30 meals; vans can **refill** at the kitchen (5 min) |
| Service time | 10 min per order |
| Day length | kitchen closes at minute 480 (16:00); vans then drive back |
| Traffic | 2 rush hours (up to 60% slower), random log-normal delays, 3 **risky zones** where delays vary more |

Each time a van becomes free, the dispatcher decides where it goes next: **a customer**, **back to
the kitchen to refill**, or **wait**. A van never changes its destination while driving.

**Reward:** −1 per lost order and −0.001 per distance unit, so one lost order costs as much as 1,000
distance units.

## 2. Pipeline

```mermaid
flowchart LR
    A[generate_data.py<br/>Solomon-style days<br/>+ 12 checks] -->|private HF dataset| B[Lightning Studio]
    B --> C[train.py --model uncertainty<br/>5-network ensemble<br/>+ calibration]
    B --> D[benchmark.py<br/>speed: fp32 / bf16 / compile<br/>+ learning check]
    C --> E[train_all.py<br/>3 models x 3 seeds<br/>PPO on GPU, 100-min budget]
    D --> E
    E -->|checkpoints every 25 updates| F[private HF model repo]
    E --> G[evaluate.py<br/>same test days for all methods<br/>3 test conditions]
    H[baselines.py<br/>Nearest Neighbor + OR-Tools] --> G
    G --> I[summary tables<br/>results/summary.md]
    I --> J[make_notebooks.py<br/>demo.ipynb + results.ipynb<br/>+ demo video]
```

| Step | What happens | Where |
|---|---|---|
| 1 | Generate the 5% dataset, run the checks, plot examples | CPU |
| 2 | Build the vectorised simulator, the slow reference simulator and both baselines; test that the two simulators agree | CPU |
| 3 | Build the models, uncertainty networks and PPO; run the whole pipeline briefly on 5% data (train → save → stop → resume → evaluate) | CPU |
| 4 | Generate the full dataset, check it, upload it to a private HF repo, download it back and check it loads | CPU |
| 5–6 | GPU speed test (simulator and full training; fp32, bf16, torch.compile) | L40S |
| 7 | Final training: seed 1 of all 3 models, then seed 2, then seed 3, with a hard deadline and HF checkpoints | L40S |
| 8 | Evaluation of every method on the same test days; OR-Tools in parallel on CPU cores | L40S + CPU |
| 9 | Notebooks (executed, saved with outputs), demo video, report | CPU |

All steps ran on a Lightning AI Studio (CPU for steps 1–4 and 9, NVIDIA L40S for steps 5–8).

## 3. Dataset

Synthetic **Solomon-style** instances: integer coordinates in a 100×100 square, kitchen in the
centre, and equal shares of the three Solomon layouts:

* **random**: customers spread uniformly
* **clustered**: 3–5 groups of customers
* **mixed**: half clustered, half random

![example instances](results/figures/examples_full.png)

| Split | Days | Seed |
|---|---|---|
| train | 100,000 | 1001 |
| validation | 1,000 | 2002 |
| test | 500 | 3003 |
| test, more orders (30 customers) | 500 | 4004 |

Each day stores coordinates, meals per order, release time (0 = known at start), time window, service
time, layout and a **traffic seed**. Every split passes **12 checks**
([results/data_checks/full_checks.json](results/data_checks/full_checks.json)), including:

* equal layout shares, and exactly 50% of orders known at the start
* new orders appear before the cutoff, and windows start after the order appears
* **every order can be reached in time after it appears** (from the kitchen, with expected traffic)
* every van can get back before closing
* traffic seeds are unique, and **no day or traffic seed is shared between splits**

A few days are also exported in Solomon's text format, with an extra `RELEASE TIME` column
(`data/full/solomon_txt/`). The data is stored in the private Hugging Face dataset repo
`dvrp-solomon-synthetic`, not in git. The number of customers and the dataset size are settings in
[configs/default.yaml](configs/default.yaml).

## 4. Simulator

[src/env.py](src/env.py) is a **batched, fully vectorised PyTorch simulator**. One tensor operation
updates thousands of days at once, with no Python loops over environments, customers or vans, and
everything stays on the GPU.

* **Decision step:** in every day of the batch, the van that becomes free first decides (ties go to
  the lowest van index).
* **Actions:** `0` = kitchen (refill), `1..N` = customer, `N+1` = wait. A waiting van decides again
  after 10 minutes or when the next order appears.
* **Action masking:** removes hidden, served or already-assigned customers, orders larger than the van's
  stock, and customers the van is *expected* to reach late. **Waiting is always allowed**, so there is
  always a valid action.
* **Traffic:** realised travel time = distance × rush-hour factor × log-normal noise. The noise depends on
  the road's risk and the rush hour, and is drawn from a hash of *(day's traffic seed, road, time bucket)*.
  So **every method faces exactly the same traffic on the same day**.
* **No leakage:** the policy sees only orders that have appeared, *expected* travel times, and the
  other vans' destinations with their *expected* free times. Hidden orders, realised travel times and the
  seed are never observed. Whether an order was served or lost is only shown once the van has arrived.
* **End of day:** the episode ends when every order is served or lost. Orders whose deadline passes
  are lost, and vans drive back to the kitchen.

[src/env_reference.py](src/env_reference.py) is a **slow, readable one-day version** of the same rules.
The tests run both simulators with the same actions and require **identical masks, rewards and
final results**:

```
tests/test_env.py   random & Nearest-Neighbor policies, worse traffic, 30 customers, valid action always
                    exists, hidden orders never visible, outcome hidden until arrival, same traffic for
                    every method, batched NN, OR-Tools runs
tests/test_data.py  all checks pass, deterministic generation, disjoint seeds, 50% known,
                    Solomon text round-trip, traffic noise is N(0,1)
```

**Speed on the L40S:** 65k decisions/s with 512 parallel days, 200k with 2,048 and 880k with 8,192.

## 5. Methods

### Learned policies (PPO, one-level decisions)

| # | Model | Encoder | Edge features | Parameters |
|---|---|---|---|---|
| 1 | **PPO + MLP** | per-node MLP + mean pooling (no message passing) | none | 142,130 |
| 2 | **PPO + GAT** | 3 GATv2-style attention layers, 4 heads, dim 64 | expected travel time, distance | 139,906 |
| 3 | **PPO + GAT + uncertainty** | same as 2 | + average predicted std, + ensemble disagreement | 140,290 |

All three share the same **17 node features** and **9 global features**, including the expected travel
time from the deciding van to every node. They also share the same **pointer decoder** (one score per
node plus a "wait" score), the same value head and the same expected travel times. The MLP width is
chosen automatically to match the GAT's parameter count ([src/models.py](src/models.py)).

### Travel-time uncertainty ([src/uncertainty.py](src/uncertainty.py))

* **Ensemble:** a deep ensemble of **5 small networks**, each predicting the **mean and variance** of
  travel time for a road at a departure time. Inputs are the road's endpoints, midpoint, distance, time
  of day and expected travel time.
* **Training data:** 300,000 sampled trips from **training days only**, with a Gaussian NLL loss. Each
  network gets its own random init and its own random mini-batches.
* **Features for model 3, per road and time bucket:** the **average predicted std** (how noisy the road
  is) and the **std of the 5 predicted means** (how much the networks disagree).

### Baselines ([src/baselines.py](src/baselines.py)), using the same information as the models

* **Nearest Neighbor:** drive to the feasible customer with the smallest expected travel time. If none
  is feasible, refill when not full, otherwise wait.
* **OR-Tools re-planning:**
  * Solves a VRP with time windows, van capacities, optional refill stops and droppable orders (each drop
    costs as much as a lost order).
  * **Re-plans whenever new orders appear**, or when a van's plan runs out while something is still
    feasible.
  * Uses expected travel times at the moment of re-planning and guided local search with **0.5 s** per
    re-plan.
  * Runs in parallel on CPU cores.

## 6. Training

| Setting | Value (same for all 3 models) |
|---|---|
| Parallel days × rollout steps | 512 × 64 = 32,768 decisions per update |
| PPO epochs / mini-batch | 4 / 2,048 |
| γ / GAE λ / clip | 0.99 / 0.95 / 0.2 |
| Learning rate | 3e-4 with linear decay to 10% |
| Entropy / value coefficients | 0.01 / 0.5 |
| Updates per run | **450** (≈ 14.7M decisions, ≈ 250k simulated days) |
| Seeds | 1, 2, 3 |
| Model selection | best validation return (the **test set is never used** for tuning) |

**Speed test** ([scripts/benchmark.py](scripts/benchmark.py), L40S, training decisions per second):

| Variant | MLP | GAT | GAT + unc. | 9 runs × 300 updates |
|---|---|---|---|---|
| fp32 | 34,587 | 12,616 | 11,599 | 96 min |
| bf16 | 33,073 | 14,797 | 13,174 | 85 min |
| torch.compile | 41,958 | 21,992 | 18,737 | 60 min |
| **bf16 + compile** | 39,278 | 29,948 | 23,848 | **50 min** |

**Learning check:** with the same seed and 30 updates, bf16 + compile served 88.8% of validation orders
against 89.8% for fp32, so it wasn't clearly worse, and it was ~35% faster. It was kept, and the time
saved went into more updates (450 instead of 300).

**Final training** ([scripts/train_all.py](scripts/train_all.py)) ran seed 1 of all 3 models, then
seed 2, then seed 3:
* **Deadline:** there was a hard 100-minute deadline, and each run got an equal share of the time
  remaining.
* **Robustness:** it ran under `nohup`, so it survived SSH disconnects. Resumable checkpoints (model,
  optimizer, RNG states) went to the private HF model repo `dvrp-graph-rl-checkpoints` every 25 updates.
* **Outcome:** all **9 runs finished all 450 updates** in 81 minutes (6.4–9.7 min per run).

![learning curves](results/figures/learning_curves.png)

## 7. Results

All methods were evaluated on the **same 500 test days with the same traffic**. PPO rows are
**mean ± std over 3 seeds**. There are three conditions:

* **normal day**: like the training data
* **more orders**: 30 customers instead of 20, same 3 vans, never seen in training
* **worse traffic**: the same test days, but traffic 50% heavier than the policies expect

### Orders served

![orders served](results/figures/served.png)

### Normal day

| Method | Served % | Lost % | Distance | Order-to-delivery (min) | Van busy % | ms / decision (one day) | ms / decision (batched) |
|---|---|---|---|---|---|---|---|
| Nearest Neighbor | 56.7 | 43.3 | 327.5 | 167.0 | 35.1 | 5.41 | 0.040 |
| OR-Tools re-planning | 85.8 | 14.2 | 492.7 | 157.4 | 49.5 | 207.7 | 207.7 |
| PPO + MLP | 87.4 ± 0.6 | 12.6 ± 0.6 | 578.0 ± 12.2 | 145.4 ± 0.3 | 56.8 ± 1.0 | 5.75 | 0.023 |
| **PPO + GAT** | **92.5 ± 0.2** | **7.5 ± 0.2** | 579.1 ± 7.0 | 146.6 ± 0.6 | 58.7 ± 1.3 | 7.60 | 0.032 |
| PPO + GAT + uncertainty | 92.1 ± 0.1 | 7.9 ± 0.1 | 570.6 ± 3.6 | 147.1 ± 1.0 | 57.6 ± 0.9 | 7.53 | 0.032 |

### More orders (30 customers)

| Method | Served % | Lost % | Distance | Order-to-delivery (min) | Van busy % |
|---|---|---|---|---|---|
| Nearest Neighbor | 43.1 | 56.9 | 300.8 | 173.2 | 35.7 |
| OR-Tools re-planning | 73.7 | 26.3 | 540.5 | 160.2 | 58.5 |
| PPO + MLP | 77.0 ± 0.3 | 23.0 ± 0.3 | 663.0 ± 5.4 | 150.1 ± 0.3 | 69.0 ± 0.6 |
| **PPO + GAT** | **81.3 ± 0.1** | **18.7 ± 0.1** | 665.3 ± 7.9 | 152.9 ± 0.7 | 71.4 ± 0.7 |
| PPO + GAT + uncertainty | 80.9 ± 0.3 | 19.1 ± 0.3 | 655.5 ± 9.3 | 153.1 ± 0.8 | 70.6 ± 1.3 |

### Worse traffic

| Method | Served % | Lost % | Distance | Order-to-delivery (min) | Van busy % |
|---|---|---|---|---|---|
| Nearest Neighbor | 55.3 | 44.7 | 325.4 | 167.1 | 37.2 |
| OR-Tools re-planning | 81.3 | 18.7 | 482.1 | 156.9 | 51.8 |
| PPO + MLP | 83.3 ± 0.5 | 16.7 ± 0.5 | 562.0 ± 12.2 | 145.8 ± 0.4 | 59.2 ± 0.9 |
| **PPO + GAT** | **88.2 ± 0.4** | **11.8 ± 0.4** | 562.1 ± 6.4 | 147.9 ± 0.7 | 61.0 ± 1.3 |
| PPO + GAT + uncertainty | 87.7 ± 0.2 | 12.3 ± 0.2 | 557.1 ± 5.5 | 149.1 ± 0.7 | 60.6 ± 1.1 |

All methods used all 3 vans on every day. The full tables are in [results/summary.md](results/summary.md),
and the per-day results for every method, seed and test set are in [results/raw/](results/raw/).

### By layout (normal day, % served)

| Method | Random | Clustered | Mixed |
|---|---|---|---|
| Nearest Neighbor | 53.8 | 60.0 | 56.3 |
| OR-Tools | 80.7 | 91.4 | 85.4 |
| PPO + MLP | 80.4 | 94.2 | 87.5 |
| PPO + GAT | 87.4 | 97.8 | 92.2 |
| PPO + GAT + uncertainty | 87.0 | 97.3 | 92.0 |

### Distance

![distance](results/figures/distance.png)

### Uncertainty accuracy

![calibration](results/figures/calibration.png)

| Test days | 50% interval | 80% | 90% | 95% | Mean abs. error | corr(predicted std, error) |
|---|---|---|---|---|---|---|
| Normal traffic | 58.2% | 86.8% | 93.5% | 95.9% | 15.2 min | 0.53 |
| Worse traffic (unseen) | 41.6% | 70.4% | 81.6% | 87.2% | 24.4 min | 0.43 |

The ensemble is slightly **too cautious** on normal traffic and **over-confident** on heavier traffic it
never saw. The disagreement between the 5 networks is small (about 1 min on average), because the test
roads look like the training roads.

### What the results show

1. **Learning beats the simple rule by a lot:** about +36 points of orders served over Nearest Neighbor.
2. **The graph matters.** With the same number of parameters, PPO + GAT serves about **5 points more**
   than PPO + MLP on every test, at almost the same distance.
3. **PPO + GAT serves more orders than OR-Tools re-planning in every test:** +1.3 orders per day on
   normal days, better on 74% of days and worse on 16%. It does this by **driving about 17% more**.
   OR-Tools is more fuel-efficient but loses more orders, and under this reward the trade is worth it.
4. **The uncertainty features did not improve service.** Compared with PPO + GAT (paired over the same
   test days):
   * **orders served:** −0.08 per day (95% CI −0.14 to −0.03)
   * **distance:** −8.5 per day (95% CI −11.3 to −5.9)

   That is a small trade-off, not a win. A likely reason is that the masks and the reward already punish
   late arrivals, and the predictable part of traffic (rush hours) is already in the expected travel
   time.
5. **The ranking holds on harder days:** more orders, and heavier traffic than expected. All methods
   drop, but the order stays the same.
6. **Speed:**
   * **PPO:** a decision takes 6–8 ms for a single day on its own and ~0.03 ms when many days run together
     on the GPU.
   * **OR-Tools:** about 200 ms per decision.

## 8. Demo

[notebooks/demo.ipynb](notebooks/demo.ipynb) runs on **CPU, offline, from saved checkpoints**. It shows
one test day with PPO + GAT + uncertainty next to Nearest Neighbor, on the same orders and the same
traffic. Vans move, new orders pop up in yellow, and served (green) and lost (red ×) orders are marked.

* **Choosing the day:** the shown day is a **typical** one, not the best one. Out of 30 random test
  days, it's the day whose difference between the two methods is closest to the average difference.
  On that day the model serves 20/20 orders and Nearest Neighbor 13/20.
* **Video:** the full day is saved as [results/videos/demo.mp4](results/videos/demo.mp4).

![demo snapshots](results/figures/demo_snapshots.png)

## 9. Project layout

```
src/
  config.py          load configs/default.yaml + command-line overrides
  data.py            Solomon-style generator, traffic model, 12 checks, Solomon text I/O (numpy only)
  env.py             batched, fully vectorised simulator (PyTorch, GPU)
  env_reference.py   slow one-day simulator used to verify env.py
  models.py          MLP, GAT and GAT+uncertainty actor-critics with a shared pointer decoder
  ppo.py             PPO with action masking, GAE, bf16/compile options, resumable checkpoints
  uncertainty.py     5-network ensemble, edge-feature tables, calibration
  baselines.py       Nearest Neighbor (batched) and OR-Tools re-planning (parallel CPU)
  storage.py         private Hugging Face dataset/checkpoint storage (cached login, token never printed)
  viz.py             instance plots, result plots, demo recording and animation
scripts/
  generate_data.py   dataset + checks + plots (+ --upload to HF)
  train.py           train one model (mlp | gat | gat_unc | uncertainty), --resume, --hf
  train_all.py       all runs in order with a hard time budget (survives SSH disconnects)
  benchmark.py       GPU speed test + bf16/compile learning check
  evaluate.py        all methods on the same test days + summary tables
  evaluate_all.sh    post-training pipeline (GPU evaluation, OR-Tools, tables, notebooks)
  demo.py            demo video from a checkpoint
  make_notebooks.py  build and execute the notebooks
configs/default.yaml every setting (problem, traffic, dataset sizes and seeds, model, PPO, HF repos)
tests/               simulator and dataset checks (pytest)
notebooks/           demo.ipynb, results.ipynb (saved with outputs; they only import from src/)
results/             summary tables, figures, per-day raw results, training logs, benchmark, demo video
```

Data, checkpoints and run folders (`data/`, `checkpoints/`, `runs/`) are not stored in git.

## 10. How to reproduce

```bash
pip install -r requirements.txt
python -m pytest -q tests                                   # 17 tests
hf auth login                                               # only needed for the HF upload/download steps
```

```bash
# Steps 1 and 4: data (5% for quick checks, then the full set, uploaded to a private HF dataset repo)
python scripts/generate_data.py --scale 0.05
python scripts/generate_data.py --scale 1 --upload

# Uncertainty ensemble (training days only) + calibration report
python scripts/train.py --model uncertainty --data data/full --hf

# Step 6: speed test on the GPU
python scripts/benchmark.py --data data/full --learning-check bf16+compile

# Step 7: all 9 runs with a 100-minute budget; re-running the same command resumes unfinished runs
nohup python scripts/train_all.py --minutes 100 --data data/full \
      --set ppo.total_updates=450 ppo.eval_every=25 ppo.ckpt_every=25 ppo.bf16=true ppo.compile=true \
      > runs/train_all.out 2>&1 &

# Steps 8-9: evaluation, tables and notebooks (waits for training to finish)
nohup python scripts/evaluate.py --data data/full --methods ortools --workers 5 > runs/ortools.out 2>&1 &
nohup bash scripts/evaluate_all.sh > runs/evaluate_all.out 2>&1 &
```

Single pieces:

```bash
python scripts/train.py --model gat --seed 1 --data data/full --time-limit 10 --hf   # one run
python scripts/train.py --model gat --seed 1 --data data/full --resume --hf          # continue it
python scripts/evaluate.py --summarize                                               # rebuild tables
python scripts/demo.py --model gat_unc --ckpt checkpoints/demo/gat_unc.pt            # demo video
```

## 11. Limitations

* **Synthetic world:** the data is synthetic (Solomon-style layouts, our own traffic model). It does not
  prove real-world routing performance.
* **Training budget:** 3 seeds and 450 PPO updates per run (≈ 100 GPU-minutes for all 9 runs). The
  validation curves are still rising slightly at the end, most for the MLP.
* **Harder tests:** the 30-customer and heavier-traffic tests were never seen in training. The models
  were not retrained for them.
* **OR-Tools setup:** OR-Tools used a 0.5 s limit per re-plan and a single travel-time snapshot. A longer
  limit or a time-dependent model would make it stronger.
* **Not done:** testing on the original Solomon benchmark files made dynamic (optional in the plan).
