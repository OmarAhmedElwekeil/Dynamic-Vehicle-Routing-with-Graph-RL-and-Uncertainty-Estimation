# Project guide: what we used, what we did, what each file does, how to run it

This is a plain-language companion to the [README](README.md) (full technical description) and the
[REPORT](REPORT.md) (results).

---

## 1. What we used

| Tool | What it was used for |
|---|---|
| **Lightning AI Studio** (`gnn-rl-project`, teamspace `test`) | The machine where everything ran: CPU for building and testing, then an **NVIDIA L40S** GPU for speed tests, training and evaluation |
| **Python 3.14 + PyTorch 2.14** | Simulator, neural networks and training (all on the GPU) |
| **PPO** (Proximal Policy Optimization) | The reinforcement-learning algorithm that trains the dispatcher |
| **GAT** (graph attention network) | The graph neural network that reads the customers and roads as a graph |
| **Deep ensemble** (5 small networks) | Predicts how uncertain each road's travel time is |
| **Google OR-Tools** | The classic optimisation baseline (vehicle routing solver) |
| **NumPy, Matplotlib, imageio-ffmpeg** | Data generation, plots, demo video |
| **pytest** | Automatic checks of the dataset and simulator |
| **Jupyter / nbconvert** | The two notebooks, executed and saved with outputs |
| **Hugging Face Hub** (private repos) | Storage for the dataset and the training checkpoints |
| **GitHub** | Storage for the code, results, notebooks and documents |

### Where things are stored

| What | Where |
|---|---|
| Code, notebooks, results, report | GitHub: `OmarAhmedElwekeil/Dynamic-Vehicle-Routing-with-Graph-RL-and-Uncertainty-Estimation`, branch `claude/happy-brown-69enl8` |
| Dataset (100k / 1k / 500 days + 500 harder days) | Private HF dataset repo **`OmarAhmedElwekeil/dvrp-solomon-synthetic`** (folder `full/`), and `data/full/` on the Studio |
| Trained models (9 runs) + uncertainty model | Private HF model repo **`OmarAhmedElwekeil/dvrp-graph-rl-checkpoints`**, and `runs/` and `checkpoints/` on the Studio |
| Working copy of everything | Studio: `~/Dynamic-Vehicle-Routing-with-Graph-RL-and-Uncertainty-Estimation` |

---

## 2. What we did, step by step

1. **Made the data (5% first).** We generated 5,000 practice days in the style of the famous Solomon
   routing benchmark: random, clustered and mixed customer layouts. Each day has 20 customers, half
   known in the morning and half appearing later. We ran 12 automatic checks, for example that every
   order can still be reached in time after it appears, and plotted examples.
2. **Built the simulator and the baselines.**
   * **Fast simulator:** a simulator that runs thousands of days at once on the GPU.
   * **Slow simulator:** a simple, readable version of the same rules.
   * **Check:** we tested that both give exactly the same results.
   * **Baselines:** two non-learning methods, *Nearest Neighbor* (always go to the closest order) and
     *OR-Tools* (an optimiser that re-plans every time new orders appear).
3. **Built the models and tested the whole pipeline (5% data, CPU).**
   * **Models:** PPO + MLP, PPO + GAT, PPO + GAT + uncertainty, and the 5 uncertainty networks.
   * **Pipeline check:** we trained briefly, saved, stopped, resumed from Hugging Face and evaluated.
     Everything worked, and the rewards started to improve.
4. **Made the full dataset.** We generated 100,000 training, 1,000 validation and 500 test days, plus 500
   harder test days with 30 customers. Then we checked them, uploaded them to a private Hugging Face
   repo, downloaded them again and confirmed they were identical.
5. **Asked for the GPU.** We switched the Studio to an L40S.
6. **Speed test.** We measured decisions per second with and without bf16 and torch.compile.
   **bf16 + compile** was about twice as fast as plain fp32 and learned about as well, so we kept it.
7. **Final training.** We trained 3 models × 3 seeds = 9 runs, 450 PPO updates each, in 81 minutes.
   Checkpoints were saved to Hugging Face every 25 updates.
8. **Evaluation.** Every method ran on the **same 500 test days with the same traffic**, in three
   conditions: normal day, more orders (30 customers) and worse traffic. The neural models were evaluated
   on the GPU and OR-Tools on the CPU cores.
9. **Demo and report.** We built the demo notebook and video, the results notebook, the README and the
   report.

**Main result:** PPO + GAT serves **92.5%** of orders on a normal day, against 85.8% for OR-Tools,
87.4% for PPO + MLP and 56.7% for Nearest Neighbor. The uncertainty features did **not** improve it
further (92.1%).

---

## 3. What each file does

### Top level

| File | What it is |
|---|---|
| `PROJECT.md` | The assignment and the project idea |
| `README.md` | Full technical description: pipeline, data, simulator, models, training, all results |
| `REPORT.md` | Short report in simple language (problem, method, results, limitations) |
| `GUIDE.md` | This file |
| `requirements.txt` | Python packages to install |
| `.gitignore` | Keeps `data/`, `checkpoints/`, `runs/` and other large or generated folders out of git |

### `configs/`

| File | What it is |
|---|---|
| `default.yaml` | **Every setting in one place:** customers (20), vans (3), capacity (30), day length, traffic (rush hours, risky zones), dataset sizes and seeds, model size, PPO settings, HF repo names. Any script can override a value with `--set key=value`, e.g. `--set problem.num_customers=30` |

### `src/` (the real code; scripts and notebooks import from here)

| File | What it does |
|---|---|
| `config.py` | Reads `default.yaml` and applies `--set` overrides |
| `data.py` | **Creates the days.** Solomon-style layouts, orders, time windows and release times. Also holds the **traffic model** (rush hours, risky zones, random delays from a seed), the **12 dataset checks**, saving/loading `.npz` files, and reading/writing Solomon text files |
| `env.py` | **The fast simulator.** Runs thousands of days at once on the GPU. Each step, the van that is free first chooses kitchen / customer / wait. It applies the masks, computes real travel times and rewards, and builds the observation (node, global and edge features). The policy never sees hidden orders or real travel times |
| `env_reference.py` | **The slow simulator.** The same rules for one day, written simply. It's used to prove `env.py` is correct, and to run OR-Tools |
| `models.py` | **The three neural networks.** PPO + MLP (no graph), PPO + GAT (graph attention with road features), PPO + GAT + uncertainty (two extra road features). All have ~140k parameters and the same decoder, which scores every customer, the kitchen and "wait" |
| `ppo.py` | **The training algorithm.** Collects experience in the simulator, computes advantages (GAE), updates the network, validates, and saves/loads resumable checkpoints |
| `uncertainty.py` | **The 5 uncertainty networks.** Trains them on training days, turns their predictions into road features for model 3, and measures calibration (do 90% intervals contain 90% of real times?) |
| `baselines.py` | **Nearest Neighbor** (runs on the fast simulator) and **OR-Tools re-planning** (runs on many CPU cores). Also `rollout()`, which runs any policy until all days are finished |
| `storage.py` | **Hugging Face upload/download:** dataset, checkpoints in the background, resuming. Uses your saved login and never prints the token |
| `viz.py` | **Pictures:** example days, result bar charts, learning curves, calibration plot, and the demo (records a day, draws snapshots, makes the video) |

### `scripts/` (commands you run in the terminal)

| File | What it does |
|---|---|
| `generate_data.py` | Makes a dataset (`--scale 0.05` for 5%, `--scale 1` for full), runs the checks, plots examples, and with `--upload` sends it to the private HF repo |
| `train.py` | Trains **one** model: `--model mlp / gat / gat_unc`, or `--model uncertainty` for the 5 networks. Options: `--seed`, `--time-limit` (minutes), `--resume`, `--hf` (save checkpoints to HF) |
| `train_all.py` | Trains **all 9 runs** in order (seed 1 of all models, then seed 2, then seed 3) within a time budget (`--minutes`). Running it again resumes unfinished runs |
| `benchmark.py` | GPU **speed test** (simulator alone, and full training with fp32 / bf16 / compile) plus a short learning check |
| `evaluate.py` | Runs methods on the test days: `--methods nn rl unc` (GPU) or `--methods ortools` (CPU). `--summarize` builds the tables |
| `evaluate_all.sh` | Everything after training in one go: waits for training to finish, GPU evaluation, picks the demo checkpoint, waits for OR-Tools, builds tables and notebooks |
| `demo.py` | Makes the demo video from a checkpoint |
| `make_notebooks.py` | Builds both notebooks and executes them, so they're saved with outputs |

### `tests/`

| File | What it checks |
|---|---|
| `test_data.py` | All 12 dataset checks pass; generation is repeatable; different seeds give different days; 50% of orders are known; Solomon text files round-trip; the traffic noise is a proper normal distribution |
| `test_env.py` | **Fast simulator = slow simulator** (random policy, Nearest Neighbor, worse traffic, 30 customers). A valid action always exists. Hidden orders are never visible. Served/lost is only shown after arrival. Every method gets the same traffic. Nearest Neighbor and OR-Tools run |

### `notebooks/`

| File | What it shows |
|---|---|
| `demo.ipynb` | **For the presentation:** one typical test day with the trained model next to Nearest Neighbor, as a table, snapshots and an embedded video. Runs on CPU without internet |
| `results.ipynb` | **All results:** tables, bar charts (served, distance, delivery time), results per layout, learning curves, uncertainty calibration, speed numbers, findings |

### `results/` (everything the evaluation produced)

| File | What it is |
|---|---|
| `summary.md` / `summary.json` | The final tables for all methods and test conditions |
| `findings.md` | The written conclusions shown at the end of `results.ipynb` |
| `raw/*.json` | Per-day results for every method, seed and test condition, plus `uncertainty_test.json` (calibration on test days) |
| `train_logs/*.csv` | Training curves of the 9 runs (loss, reward, validation scores per update) |
| `train_all_status.json` | Start/end time and time limit of each training run |
| `benchmark_speed.json` | GPU speed test numbers |
| `benchmark_learning.json`, `benchmark.json` | The bf16 + compile learning check |
| `uncertainty_validation.json` | Calibration of the uncertainty networks on validation days |
| `data_checks/full_checks.json` | The 12 checks for every split of the full dataset |
| `figures/*.png` | All plots (examples, served, distance, delivery time, learning curves, calibration, demo snapshots) |
| `videos/demo.mp4` | The demo video |

### Folders that exist only on the Studio (not in git)

| Folder | What it holds |
|---|---|
| `data/s05/`, `data/full/` | The 5% and full datasets (`train.npz`, `val.npz`, `test.npz`, `test_more.npz`) |
| `checkpoints/uncertainty.pt` | The 5 uncertainty networks |
| `checkpoints/demo/gat_unc.pt` | The checkpoint used in the demo (best validation run of GAT + uncertainty) |
| `runs/<model>_s<seed>/` | Each training run: `ckpt_best.pt`, `ckpt_last.pt`, `log.csv`, `train.log` |
| `runs/*.out` | Terminal output of training, OR-Tools and evaluation |

---

## 4. How to run it

All commands are run **on the Studio**, in a terminal, from the project folder:

```bash
cd ~/Dynamic-Vehicle-Routing-with-Graph-RL-and-Uncertainty-Estimation
```

### A. Show the demo (CPU is enough)

Open `notebooks/demo.ipynb` in the Studio and press **Run All**, or just scroll: the outputs are already
saved. To make the video again from the terminal:

```bash
python scripts/demo.py --model gat_unc --ckpt checkpoints/demo/gat_unc.pt
```

### B. Look at the results (CPU)

Open `notebooks/results.ipynb`. To rebuild both notebooks with fresh outputs:

```bash
python scripts/make_notebooks.py
```

### C. Check that everything works (CPU, about 10 seconds)

```bash
python -m pytest -q tests
```

### D. Run the whole project again from scratch

Steps 1–4 run on CPU and steps 5–8 on the GPU. Switch the Studio to a GPU only when you reach step 5.

```bash
# 0. once per Studio: packages and Hugging Face login
pip install -r requirements.txt imageio-ffmpeg
hf auth login

# 1. data
python scripts/generate_data.py --scale 0.05          # 5% practice set
python scripts/generate_data.py --scale 1 --upload    # full set, uploaded to private HF

# 2. uncertainty networks (trained on training days only)
python scripts/train.py --model uncertainty --data data/full --hf

# 3. quick pipeline test on the 5% data (CPU, a few minutes)
python scripts/train.py --model gat --seed 1 --data data/s05 --device cpu --time-limit 3 \
       --set ppo.num_envs=32 ppo.rollout_steps=32 ppo.minibatch_size=256

# ---- switch the Studio to the L40S GPU here ----

# 4. speed test (~10 min)
python scripts/benchmark.py --data data/full --learning-check bf16+compile

# 5. final training of all 9 runs (~80-100 min); safe if SSH disconnects
nohup python scripts/train_all.py --minutes 100 --data data/full \
      --set ppo.total_updates=450 ppo.eval_every=25 ppo.ckpt_every=25 ppo.bf16=true ppo.compile=true \
      > runs/train_all.out 2>&1 &
tail -f runs/train_all.out                            # watch progress (Ctrl-C only stops watching)

# 6. evaluation + tables + notebooks (start right after step 5; waits for training to end)
nohup python scripts/evaluate.py --data data/full --methods ortools --workers 5 > runs/ortools.out 2>&1 &
nohup bash scripts/evaluate_all.sh > runs/evaluate_all.out 2>&1 &
# when runs/evaluate_all.out says "ALL EVALUATION DONE", turn the GPU off
```

### E. Useful single commands

```bash
# train one model for 10 minutes and save checkpoints to Hugging Face
python scripts/train.py --model gat_unc --seed 1 --data data/full --time-limit 10 --hf

# continue that run later (from the local checkpoint, or downloaded from HF if missing)
python scripts/train.py --model gat_unc --seed 1 --data data/full --resume --hf

# evaluate only Nearest Neighbor and the trained models, then rebuild the tables
python scripts/evaluate.py --data data/full --methods nn rl --device cuda
python scripts/evaluate.py --summarize

# try a different problem size, e.g. 30 customers
python scripts/generate_data.py --scale 0.05 --set problem.num_customers=30
```

### F. If something goes wrong

| Problem | Fix |
|---|---|
| `401` / `not logged in` from Hugging Face | Run `hf auth login` on the Studio again (each Studio keeps its own login) |
| `429 Too Many Requests` from Hugging Face | Temporary rate limit; the checkpoint is still on disk in `runs/`. Re-upload later, or just re-run the command with `--resume --hf` |
| Training stopped (disconnect, time limit) | Run the same `train_all.py` or `train.py ... --resume` command again; it continues from the last checkpoint |
| `CUDA not available` | The Studio is on CPU. Add `--device cpu`, or switch the machine to a GPU |
| Video saved as `.gif` instead of `.mp4` | ffmpeg is missing: `pip install imageio-ffmpeg` |
| GPU credits | Do steps 1–3 and the notebooks on CPU. Only switch to the GPU for steps 4–6, and turn it off as soon as `ALL EVALUATION DONE` appears |
