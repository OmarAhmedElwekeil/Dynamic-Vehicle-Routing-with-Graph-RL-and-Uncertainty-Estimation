# Short report: Dynamic Vehicle Routing with Graph RL and Uncertainty Estimation

## 1. The problem

A kitchen delivers identical ready meals with **3 vans** to **20 customers** per day. Half of the orders
are known at 08:00; the other half **appear during the day** (until minute 300). Each order has a **time
window**: an early van waits, a late van **loses the order** and keeps the meal. A van carries up to 30
meals and can **refill** at the kitchen. Traffic has **two rush hours**, **random delays**, and three
**risky zones** where delays vary more. The kitchen closes at minute 480 and vans drive back.

Every time a van becomes free, the dispatcher chooses: drive to a customer, return to refill, or wait.
A van never changes destination while driving.

## 2. The graph and the decision problem

* **Graph:** the kitchen and the customers whose orders have appeared are nodes; every pair is connected.
  *Node features:* position, meals, time-window start/end relative to now, status (open / assigned /
  served / lost / hidden), expected travel time from the deciding van, slack to the deadline, whether the
  van's stock is enough, where the other vans are heading and when they are expected to be free.
  *Edge features:* expected travel time at the current time, distance, and (model 3 only) the predicted
  spread of travel time and how much the 5 uncertainty networks disagree.
* **State the policy sees:** only what a real dispatcher would know. Hidden orders, realised travel times
  and the traffic seed are never shown; served/lost is revealed when the van arrives.
* **Actions:** kitchen, one of the customers, or wait. **Masking** removes hidden, served or assigned
  customers, orders larger than the van's stock, and customers the van is expected to reach late. Waiting
  is always allowed.
* **Reward:** −1 per lost order, −0.001 per distance unit (one lost order = 1,000 distance units).
* **Episode:** one day; it ends when every order is served or lost.

## 3. Data

Synthetic, **Solomon-style** instances (integer coordinates in a 100×100 square, kitchen in the
centre): one third random, one third clustered, one third mixed. **100,000 training, 1,000 validation,
500 test** days, generated with different fixed seeds (no shared days or traffic seeds). Every order is
checked to be reachable in time after it appears, and every van can get back before closing. A harder
test set with **30 customers** (same 3 vans) was generated separately. Data is in a private Hugging Face
dataset repo.

## 4. Methods

| Method | Notes |
|---|---|
| Nearest Neighbor | drive to the closest feasible order; refill when nothing fits; else wait |
| OR-Tools | VRP with time windows, van capacities and refills; **re-plans whenever new orders appear**; 0.5 s per re-plan |
| PPO + MLP | per-customer network + pooling (no graph) |
| PPO + GAT | 3 graph-attention layers using edge features |
| PPO + GAT + uncertainty | same GAT + 2 uncertainty edge features from a 5-network ensemble |

All PPO models have ~140k parameters, the same decoder, the same expected travel times and the same PPO
settings (512 parallel days × 64 steps, mini-batch 2,048, 4 epochs, 450 updates ≈ 15M decisions).
The uncertainty ensemble (5 small networks predicting mean and variance of travel time) was trained on
training days only. Training used an NVIDIA L40S with bf16 and torch.compile, which were kept because
a learning check showed no clear loss in quality (88.8% vs 89.8% served after 30 updates) and training
was ~35% faster. The simulator runs fully on the GPU (65k–880k decisions/s) and was checked against a
slow reference simulator: identical masks, rewards and results.

## 5. Results (500 test days, same traffic for every method; PPO: mean ± std over 3 seeds)

| Method | Served, normal day | Served, 30 customers | Served, worse traffic | Distance (normal) | Order-to-delivery (min) | ms / decision (one day) |
|---|---|---|---|---|---|---|
| Nearest Neighbor | 56.7% | 43.1% | 55.3% | 328 | 167 | 5.4 |
| OR-Tools re-planning | 85.8% | 73.7% | 81.3% | 493 | 157 | 208 |
| PPO + MLP | 87.4 ± 0.6% | 77.0 ± 0.3% | 83.3 ± 0.5% | 578 | 145 | 5.8 |
| **PPO + GAT** | **92.5 ± 0.2%** | **81.3 ± 0.1%** | **88.2 ± 0.4%** | 579 | 147 | 7.6 |
| PPO + GAT + uncertainty | 92.1 ± 0.1% | 80.9 ± 0.3% | 87.7 ± 0.2% | 571 | 147 | 7.5 |

Full tables (lost %, van use, batched time per decision): `results/summary.md`. Plots and the
uncertainty calibration: `notebooks/results.ipynb`.

## 6. What this shows

1. A learned dispatcher is much better than the simple rule (≈ +36 points of orders served).
2. **The graph encoder is the important part:** +5 points over an MLP of the same size.
3. PPO + GAT serves more orders than OR-Tools re-planning in every test, but drives ≈ 17% more.
4. **Our uncertainty features did not help**: −0.08 orders per day (small but consistent) and −8.5
   distance per day compared with PPO + GAT. The uncertainty networks themselves are reasonably calibrated
   on normal traffic (90% interval covers 93.5%) but over-confident on the unseen heavier traffic (81.6%).
5. All learned models generalise to 30 customers and heavier traffic without retraining, with the same
   ranking.

## 7. Limitations (honest)

* Synthetic data and our own traffic model; not evidence of real-world performance.
* Only 3 training seeds and 450 PPO updates per run (time budget ≈ 100 GPU-minutes for all 9 runs). The
  validation curves are still rising slightly at the end (most for the MLP), so longer training may help.
* OR-Tools had a short time limit and a static travel-time snapshot; a stronger setup could close the gap.
* The demo day is chosen as a *typical* day (closest to the average difference between the model and
  Nearest Neighbor), not the best one.
* Not done (time): testing on the original Solomon benchmark files made dynamic.
