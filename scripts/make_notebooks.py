"""Build notebooks/demo.ipynb and notebooks/results.ipynb and execute them so
they are saved with their outputs. The notebooks only import code from src/.

  python scripts/make_notebooks.py            # both
  python scripts/make_notebooks.py demo       # one
"""
import os
import sys

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "notebooks")
SETUP = """import os, sys, json
sys.path.insert(0, os.path.abspath('..'))
import warnings; warnings.filterwarnings('ignore')
import numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, Video, display
from src.config import load_config, resolve
torch.set_num_threads(4)
cfg = load_config()

def show(fig, path):
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    display(Image(filename=path))"""


def md(s):
    return nbformat.v4.new_markdown_cell(s)


def code(s):
    return nbformat.v4.new_code_cell(s)


def demo_notebook():
    return [
        md("# Demo: one delivery day\n\n"
           "A kitchen (black square) sends **3 vans** (triangles) to **20 customers**. Half of the orders are known "
           "in the morning; the rest **appear during the day** (they pop up in yellow). Every order has a time window: "
           "a van that arrives late **loses the order** (red X). Traffic is slower in rush hours and some roads "
           "(pink) are less predictable.\n\n"
           "Left: our trained policy (**PPO + GAT + uncertainty**). Right: the **Nearest Neighbor** rule "
           "(always drive to the closest order). Both face exactly the same orders and the same traffic.\n\n"
           "Everything runs on the CPU, offline, from saved checkpoints."),
        code(SETUP + """
from src import data as D
from src.baselines import nearest_neighbor_act
from src.viz import POLICY_TITLES, animate_days, load_policy, record_day, snapshots, typical_instance

MODEL = 'gat_unc'
test = D.load_split(resolve('data/full/test.npz'))
act, unc_fn = load_policy(MODEL, resolve(f'checkpoints/demo/{MODEL}.pt'), cfg, resolve('checkpoints/uncertainty.pt'))
print('test instances:', test['demand'].shape[0])"""),
        md("## 1. Pick a typical test day\nWe compare both methods on 30 random test days and show the day whose "
           "difference is closest to the average difference (so this is not a hand-picked lucky day)."),
        code("""i, avg_gap = typical_instance(test, cfg, act, unc_fn, candidates=30)
print(f'test instance {i} ({D.CLASS_NAMES[int(test["cls"][i])]} layout); '
      f'on average our model serves {avg_gap:+.1f} more orders per day than Nearest Neighbor on these 30 days')"""),
        md("## 2. Run the day with both methods"),
        code("""recs = [(POLICY_TITLES[MODEL], record_day(test, i, cfg, act, unc_fn)),
        ('Nearest Neighbor', record_day(test, i, cfg, nearest_neighbor_act))]
rows = ['| | served | lost | distance | avg. order-to-delivery (min) |', '|---|---|---|---|---|']
for title, rec in recs:
    m = rec['metrics']
    rows.append(f"| {title} | {m['served']:.0f} | {m['lost']:.0f} | {m['distance']:.0f} | {m['delivery_time']:.0f} |")
display(Markdown('\\n'.join(rows)))"""),
        md("## 3. Snapshots through the day\nClock starts at 08:00. Lines are the roads each van has driven so far."),
        code("""end = max(rec['end'] for _, rec in recs)
show(snapshots(recs, cfg, [60, 180, 300, end]), resolve('results/figures/demo_snapshots.png'))"""),
        md("## 4. The whole day as a video\nThe video is also saved to `results/videos/demo.mp4`."),
        code("""os.makedirs(resolve('results/videos'), exist_ok=True)
fig, anim, path = animate_days(recs, cfg, path=resolve('results/videos/demo.mp4'), step=3.0, fps=10)
plt.close(fig)
print('saved', os.path.relpath(path, resolve('.')))
Video(path, embed=True, width=900, html_attributes='controls loop')"""),
    ]


def results_notebook():
    return [
        md("# Results\n\nAll numbers come from files saved by `scripts/evaluate.py` and the training runs; this "
           "notebook only reads and plots them. All methods were run on the **same 500 test days** with the "
           "**same traffic**. The test set was never used for training or tuning (model selection used the "
           "validation set).\n\nThree test conditions:\n"
           "* **normal day** – like the training data\n"
           "* **more orders** – 30 customers instead of 20, same 3 vans (never seen in training)\n"
           "* **worse traffic** – the same days, but traffic is 50% heavier than the policies expect\n\n"
           "PPO models: mean ± standard deviation over the finished training seeds."),
        code(SETUP + """
import glob
from src.viz import bar_metric, calibration_plot, learning_curves
summary = json.load(open(resolve('results/summary.json')))
display(Markdown(open(resolve('results/summary.md')).read()))"""),
        md("## Orders served\nHigher is better."),
        code("show(bar_metric(summary, 'served_pct', 'orders served (%)'), resolve('results/figures/served.png'))"),
        md("## Distance driven\nLower is better, but only meaningful next to orders served: driving less while losing "
           "more orders is not an improvement."),
        code("show(bar_metric(summary, 'distance', 'distance per day'), resolve('results/figures/distance.png'))"),
        md("## Order-to-delivery time\nMinutes from the moment an order appears to the moment it is handed over "
           "(served orders only)."),
        code("show(bar_metric(summary, 'delivery_time', 'minutes'), resolve('results/figures/delivery_time.png'))"),
        md("## By layout (normal test days)\nOrders served (%) for random, clustered and mixed customer layouts."),
        code("""from src import data as D
test = D.load_split(resolve('data/full/test.npz'))
cls = test['cls']
names = {'nn': 'Nearest Neighbor', 'ortools': 'OR-Tools', 'mlp': 'PPO + MLP', 'gat': 'PPO + GAT', 'gat_unc': 'PPO + GAT + unc.'}
rows = ['| method | random | clustered | mixed |', '|---|---|---|---|']
for key, name in names.items():
    files = sorted(glob.glob(resolve(f'results/raw/{key}_s*_test.json')))
    if not files:
        continue
    per = []
    for f in files:
        r = json.load(open(f))['per_instance']
        inst, served = np.array(r['inst'], dtype=int), np.array(r['served_pct'])
        per.append([served[cls[inst] == k].mean() for k in range(3)])
    per = np.array(per)
    rows.append(f'| {name} | ' + ' | '.join(f'{per[:, k].mean():.1f}' for k in range(3)) + ' |')
display(Markdown('\\n'.join(rows)))"""),
        md("## Learning curves (validation set)"),
        code("""import csv
logs = {}
for kind in ['mlp', 'gat', 'gat_unc']:
    runs = []
    for p in sorted(glob.glob(resolve(f'results/train_logs/{kind}_s*.csv'))):
        rows = [r for r in csv.DictReader(open(p)) if r.get('val_served_pct')]
        runs.append({'update': [int(r['update']) for r in rows],
                     'val_served_pct': [float(r['val_served_pct']) for r in rows],
                     'val_distance': [float(r['val_distance']) for r in rows]})
    if runs:
        logs[kind] = runs
show(learning_curves(logs), resolve('results/figures/learning_curves.png'))"""),
        md("## How good is the travel-time uncertainty?\nThe 5 networks give a predicted spread for every road. If "
           "they are well calibrated, a 90% interval should contain the real travel time 90% of the time "
           "(dashed line). Checked on test days with normal and with worse traffic."),
        code("""unc = json.load(open(resolve('results/raw/uncertainty_test.json')))
show(calibration_plot({'normal traffic': unc['test'], 'worse traffic': unc['test_traffic']}),
     resolve('results/figures/calibration.png'))
for k, v in unc.items():
    print(f"{k:13s} coverage {v['coverage']}  mean abs. error {v['mae_minutes']:.1f} min  "
          f"corr(predicted std, actual error) {v['corr_std_vs_abs_error']:.2f}")"""),
        md("## Speed\nDecisions per second on the L40S GPU (training) and time per decision at test time."),
        code("""b = json.load(open(resolve('results/benchmark_speed.json')))
lc = json.load(open(resolve('results/benchmark_learning.json')))['learning_check']
rows = ['| variant | MLP | GAT | GAT+unc | all 9 runs, 300 updates (min) |', '|---|---|---|---|---|']
for v, r in b['training'].items():
    if 'mlp' in r and 'decisions_per_s' in r['mlp']:
        rows.append(f"| {v} | {r['mlp']['decisions_per_s']:,.0f} | {r['gat']['decisions_per_s']:,.0f} | "
                    f"{r['gat_unc']['decisions_per_s']:,.0f} | {r.get('minutes_all_9_runs', float('nan')):.0f} |")
display(Markdown('**Training decisions per second (L40S)**\\n\\n' + '\\n'.join(rows)))
display(Markdown('**Simulator only:** ' + ', '.join(f"{int(k):,} envs: {v:,} decisions/s" for k, v in b['simulator'].items())))
display(Markdown('**Learning check (30 updates, same seed):** ' + '; '.join(
    f"{r['variant']}: val served {r['val_served_pct']:.1f}%" for r in lc)))"""),
        md("## What the results show\n\n" + open(os.path.join(ROOT, "results", "findings.md")).read()
           if os.path.exists(os.path.join(ROOT, "results", "findings.md")) else "## What the results show\n\n(see README)"),
    ]


def build(name, cells):
    nb = nbformat.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path = os.path.join(NB, f"{name}.ipynb")
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": NB}})
    nbformat.write(nb, path)
    print("wrote", path)


if __name__ == "__main__":
    os.makedirs(NB, exist_ok=True)
    which = sys.argv[1:] or ["demo", "results"]
    if "demo" in which:
        build("demo", demo_notebook())
    if "results" in which:
        build("results", results_notebook())
