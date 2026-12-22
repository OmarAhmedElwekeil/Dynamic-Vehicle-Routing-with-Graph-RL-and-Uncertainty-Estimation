"""Final training: seed 1 of all 3 models, then seed 2, then seed 3, with a
hard overall deadline. Start it with nohup so it survives an SSH disconnect:

  nohup python scripts/train_all.py --minutes 100 --data data/full > runs/train_all.out 2>&1 &

Each run gets an equal share of the remaining time (and stops early at the
configured number of updates). Checkpoints go to the private HF model repo.
Re-running the command resumes unfinished runs from their last checkpoint.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, required=True, help="total time budget for all runs")
    ap.add_argument("--data", default="data/full")
    ap.add_argument("--models", nargs="*", default=["mlp", "gat", "gat_unc"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    deadline = time.time() + args.minutes * 60
    runs = [(s, m) for s in args.seeds for m in args.models]
    status_path = os.path.join(ROOT, "runs", "train_all_status.json")
    os.makedirs(os.path.dirname(status_path), exist_ok=True)
    status = {"started": time.strftime("%H:%M:%S"), "deadline": time.strftime("%H:%M:%S", time.localtime(deadline)),
              "runs": {}}
    for k, (seed, model) in enumerate(runs):
        left = deadline - time.time()
        if left < 60:
            print(f"deadline reached: skipping {model} seed {seed} and later runs", flush=True)
            break
        share = left / (len(runs) - k) / 60
        name = f"{model}_s{seed}"
        print(f"[{time.strftime('%H:%M:%S')}] start {name} with up to {share:.1f} min", flush=True)
        status["runs"][name] = {"start": time.strftime("%H:%M:%S"), "limit_min": round(share, 2)}
        json.dump(status, open(status_path, "w"), indent=1)
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "train.py"), "--model", model, "--seed", str(seed),
               "--data", args.data, "--time-limit", f"{share:.3f}", "--hf", "--resume"]
        if args.set:
            cmd += ["--set", *args.set]
        rc = subprocess.call(cmd, cwd=ROOT)
        status["runs"][name].update(end=time.strftime("%H:%M:%S"), returncode=rc)
        json.dump(status, open(status_path, "w"), indent=1)
        print(f"[{time.strftime('%H:%M:%S')}] finished {name} (exit {rc})", flush=True)
    status["finished"] = time.strftime("%H:%M:%S")
    json.dump(status, open(status_path, "w"), indent=1)
    print("ALL TRAINING STOPPED", flush=True)


if __name__ == "__main__":
    main()
