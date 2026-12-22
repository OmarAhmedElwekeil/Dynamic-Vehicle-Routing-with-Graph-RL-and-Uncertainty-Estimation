#!/bin/bash
# After training: GPU evaluation of all checkpoints + NN, uncertainty accuracy,
# summary tables, training logs for the notebooks, demo checkpoint, notebooks.
# Run with nohup on the Studio:  nohup bash scripts/evaluate_all.sh > runs/evaluate_all.out 2>&1 &
cd "$(dirname "$0")/.."
echo "[$(date +%T)] waiting for training to stop"
until grep -q "ALL TRAINING STOPPED" runs/train_all.out 2>/dev/null; do sleep 10; done
echo "[$(date +%T)] training stopped; evaluating on GPU"
python scripts/evaluate.py --data data/full --methods nn rl unc --device cuda --ckpt best
mkdir -p results/train_logs
for d in runs/*_s[0-9]; do [ -f $d/log.csv ] && cp $d/log.csv results/train_logs/$(basename $d).csv; done
cp runs/train_all_status.json results/ 2>/dev/null
# demo checkpoint: the GAT+uncertainty seed with the best validation return (never the test set)
python - <<'PY'
import glob, shutil, torch, os
best = max(glob.glob("runs/gat_unc_s*/ckpt_best.pt"), key=lambda p: torch.load(p, map_location="cpu", weights_only=False)["best_val"])
os.makedirs("checkpoints/demo", exist_ok=True); shutil.copy(best, "checkpoints/demo/gat_unc.pt"); print("demo checkpoint:", best)
PY
echo "[$(date +%T)] GPU EVALUATION DONE"
echo "[$(date +%T)] waiting for OR-Tools"
while pgrep -f "methods ortools" >/dev/null; do sleep 10; done
python scripts/evaluate.py --summarize
echo "[$(date +%T)] building notebooks"
python scripts/make_notebooks.py
echo "[$(date +%T)] ALL EVALUATION DONE"
