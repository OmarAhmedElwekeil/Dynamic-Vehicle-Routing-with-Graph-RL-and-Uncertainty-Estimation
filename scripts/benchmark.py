"""Speed test: decisions per second for the simulator alone and for full PPO
training, with/without bf16 and torch.compile, and an estimate for all 9 runs.

  python scripts/benchmark.py --data data/full --device cuda
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from src import data as D  # noqa: E402
from src import uncertainty as U  # noqa: E402
from src.config import load_config, resolve  # noqa: E402
from src.env import DVRPEnv  # noqa: E402
from src.models import build_model  # noqa: E402
from src.ppo import PPO  # noqa: E402


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def sim_speed(train, cfg, device, B, steps=200):
    env = DVRPEnv(train, cfg, batch_size=B, device=device, auto_reset=True)
    g = torch.Generator(device=device).manual_seed(0)
    for _ in range(10):
        obs = env.observe()
        env.step(torch.multinomial(obs["mask"].float(), 1, generator=g).squeeze(1))
    sync(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        obs = env.observe()
        env.step(torch.multinomial(obs["mask"].float(), 1, generator=g).squeeze(1))
    sync(device)
    return B * steps / (time.perf_counter() - t0)


def train_speed(kind, train, cfg, device, unc_fn, updates=3):
    torch.manual_seed(0)
    env = DVRPEnv(train, cfg, batch_size=cfg["ppo"]["num_envs"], device=device, auto_reset=True,
                  unc_fn=unc_fn if kind == "gat_unc" else None)
    model = build_model(kind, cfg).to(device)
    ppo = PPO(model, env, cfg, resolve("runs/_bench"), log=lambda m: None)
    ppo.collect()
    ppo.learn()  # warm-up (and compilation)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(updates):
        ppo.collect()
        ppo.learn()
    sync(device)
    dt = (time.perf_counter() - t0) / updates
    return {"sec_per_update": dt, "decisions_per_s": ppo.buf.act.numel() / dt}


def learning_check(kind, train, val, cfg, device, unc_fn, updates, variant):
    """Same seed, same number of updates: compare learning with a speed variant."""
    import copy
    c = copy.deepcopy(cfg)
    c["ppo"]["bf16"], c["ppo"]["compile"] = "bf16" in variant, "compile" in variant
    c["ppo"]["total_updates"], c["ppo"]["eval_every"], c["ppo"]["ckpt_every"] = updates, updates, 10 ** 9
    torch.manual_seed(0)
    env = DVRPEnv(train, c, batch_size=c["ppo"]["num_envs"], device=device, auto_reset=True, sample_seed=0,
                  unc_fn=unc_fn if kind == "gat_unc" else None)
    model = build_model(kind, c).to(device)
    ppo = PPO(model, env, c, resolve(f"runs/_bench_{variant}"), log=lambda m: None,
              val_env_fn=lambda: DVRPEnv(val, c, device=device, unc_fn=unc_fn if kind == "gat_unc" else None))
    t0 = time.perf_counter()
    hist = ppo.train()
    last = [h["ep_return"] for h in hist[-5:] if "ep_return" in h]
    return {"variant": variant, "updates": updates, "minutes": (time.perf_counter() - t0) / 60,
            "train_return_last5": float(sum(last) / max(len(last), 1)), "val_return": hist[-1].get("val_return"),
            "val_served_pct": hist[-1].get("val_served_pct")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/full")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--updates", type=int, default=3)
    ap.add_argument("--variants", nargs="*", default=["fp32", "bf16", "compile", "bf16+compile"])
    ap.add_argument("--learning-check", nargs="*", default=[], help="variants to compare against fp32")
    ap.add_argument("--check-updates", type=int, default=30)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(None, args.set)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    train = D.load_split(os.path.join(resolve(args.data), "train.npz"))
    unc_fn = U.make_unc_fn(U.load(resolve("checkpoints/uncertainty.pt"), device), cfg)
    out = {"device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
           "num_envs": cfg["ppo"]["num_envs"], "rollout_steps": cfg["ppo"]["rollout_steps"],
           "minibatch": cfg["ppo"]["minibatch_size"], "simulator": {}, "training": {}}
    for B in [512, 2048, 8192]:
        out["simulator"][B] = round(sim_speed(train, cfg, device, B))
        print(f"simulator only, {B} envs: {out['simulator'][B]:,} decisions/s", flush=True)
    for variant in args.variants:
        cfg["ppo"]["bf16"] = "bf16" in variant
        cfg["ppo"]["compile"] = "compile" in variant
        res = {}
        for kind in ["mlp", "gat", "gat_unc"]:
            try:
                res[kind] = train_speed(kind, train, cfg, device, unc_fn, args.updates)
                print(f"{variant:13s} {kind:8s} {res[kind]['decisions_per_s']:9,.0f} decisions/s "
                      f"({res[kind]['sec_per_update']:.2f} s/update)", flush=True)
            except Exception as ex:
                res[kind] = {"error": str(ex)[:300]}
                print(f"{variant:13s} {kind:8s} failed: {str(ex)[:200]}", flush=True)
        out["training"][variant] = res
        ok = [r for r in res.values() if "sec_per_update" in r]
        if len(ok) == 3:
            per_seed = sum(r["sec_per_update"] for r in ok) * cfg["ppo"]["total_updates"] / 60
            print(f"{variant:13s} -> {cfg['ppo']['total_updates']} updates x 3 models = {per_seed:.1f} min per seed, "
                  f"{3 * per_seed:.1f} min for all 9 runs", flush=True)
            res["minutes_all_9_runs"] = 3 * per_seed
    if args.learning_check:
        val = D.load_split(os.path.join(resolve(args.data), "val.npz"))
        out["learning_check"] = []
        for variant in ["fp32"] + args.learning_check:
            r = learning_check("gat_unc", train, val, cfg, device, unc_fn, args.check_updates, variant)
            out["learning_check"].append(r)
            print(f"learning check {variant:13s}: {r['updates']} updates in {r['minutes']:.1f} min, "
                  f"train return {r['train_return_last5']:.3f}, val return {r['val_return']:.3f}, "
                  f"val served {r['val_served_pct']:.1f}%", flush=True)
    os.makedirs(resolve("results"), exist_ok=True)
    with open(resolve("results/benchmark.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
