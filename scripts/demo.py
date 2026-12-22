"""Animate one day: the trained policy next to Nearest Neighbor on the same
instance (same traffic). Runs on CPU, offline, from a saved checkpoint.

  python scripts/demo.py --model gat_unc --ckpt checkpoints/demo/gat_unc.pt --out results/videos/demo.mp4
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src import data as D  # noqa: E402
from src import uncertainty as U  # noqa: E402
from src.baselines import nearest_neighbor_act  # noqa: E402
from src.config import load_config, resolve  # noqa: E402
from src.models import build_model  # noqa: E402
from src.viz import animate_days, record_day  # noqa: E402

TITLES = {"mlp": "PPO + MLP", "gat": "PPO + GAT", "gat_unc": "PPO + GAT + uncertainty"}


def load_policy(kind, ckpt_path, cfg):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(kind, cfg).eval()
    model.load_state_dict(ck["model"])

    @torch.no_grad()
    def act(env, obs):
        logits, _ = model(obs)
        return logits.argmax(1)

    unc_fn = None
    if kind == "gat_unc":
        unc_fn = U.make_unc_fn(U.load(resolve("checkpoints/uncertainty.pt")), cfg)
    return act, unc_fn


def pick_instance(data, cfg, act, unc_fn, candidates=30, seed=0):
    """A *typical* day: the instance whose model-vs-NN difference in served
    orders is closest to the average difference (no cherry-picking)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(data["demand"].shape[0], min(candidates, data["demand"].shape[0]), replace=False)
    gaps = []
    for i in idx:
        a = record_day(data, int(i), cfg, act, unc_fn)["metrics"]["served"]
        b = record_day(data, int(i), cfg, nearest_neighbor_act)["metrics"]["served"]
        gaps.append(a - b)
    gaps = np.array(gaps)
    return int(idx[np.argmin(np.abs(gaps - gaps.mean()))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gat_unc", choices=list(TITLES))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/full")
    ap.add_argument("--instance", type=int, default=None)
    ap.add_argument("--out", default="results/videos/demo.mp4")
    args = ap.parse_args()
    cfg = load_config()
    torch.set_num_threads(4)
    data = D.load_split(os.path.join(resolve(args.data), "test.npz"))
    act, unc_fn = load_policy(args.model, resolve(args.ckpt), cfg)
    i = args.instance if args.instance is not None else pick_instance(data, cfg, act, unc_fn)
    model_rec = record_day(data, i, cfg, act, unc_fn)
    nn_rec = record_day(data, i, cfg, nearest_neighbor_act)
    for title, rec in [(TITLES[args.model], model_rec), ("Nearest Neighbor", nn_rec)]:
        m = rec["metrics"]
        print(f"{title:28s} served {m['served']:.0f}  lost {m['lost']:.0f}  distance {m['distance']:.0f}")
    out = resolve(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    _, _, saved = animate_days([(TITLES[args.model], model_rec), ("Nearest Neighbor", nn_rec)], cfg, path=out)
    print("instance", i, "video saved to", saved)


if __name__ == "__main__":
    main()
