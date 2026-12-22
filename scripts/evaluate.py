"""Evaluate all methods on the same test instances (never used for tuning).

Test sets:
  test          normal day
  test_more     more orders (30 customers, same 3 vans)
  test_traffic  same instances as `test`, heavier traffic than expected

  python scripts/evaluate.py --data data/full --methods rl nn          # GPU/CPU
  python scripts/evaluate.py --data data/full --methods ortools          # CPU cores
  python scripts/evaluate.py --summarize                                 # tables
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from src import data as D  # noqa: E402
from src.config import load_config, resolve  # noqa: E402

METRICS = ["served_pct", "lost_pct", "distance", "delivery_time", "vans_used", "van_busy_pct", "decisions",
           "ms_per_decision", "return"]
LABELS = {"nn": "Nearest Neighbor", "ortools": "OR-Tools re-planning", "mlp": "PPO + MLP",
          "gat": "PPO + GAT", "gat_unc": "PPO + GAT + uncertainty"}
SETS = ["test", "test_more", "test_traffic"]


def test_sets(data_dir, cfg):
    test = D.load_split(os.path.join(data_dir, "test.npz"))
    more = D.load_split(os.path.join(data_dir, "test_more.npz"))
    sev = cfg["data"]["worse_traffic_severity"]
    return {"test": (test, 1.0), "test_more": (more, 1.0), "test_traffic": (test, sev)}


def to_rows(info, n_customers):
    out = {}
    for k, v in info.items():
        out[k] = np.asarray(v.numpy() if hasattr(v, "numpy") else v, dtype=float)
    out["lost_pct"] = 100 * out["lost"] / n_customers
    return out


def save_raw(out_dir, method, seed, name, rows, extra=None):
    os.makedirs(out_dir, exist_ok=True)
    rec = {"method": method, "seed": seed, "set": name,
           "per_instance": {k: (v.tolist() if np.ndim(v) else float(v)) for k, v in rows.items()}}
    rec.update(extra or {})
    with open(os.path.join(out_dir, f"{method}_s{seed}_{name}.json"), "w") as f:
        json.dump(rec, f)


def eval_rl_and_nn(args, cfg):
    import torch
    from src import uncertainty as U
    from src.baselines import nearest_neighbor_act, rollout
    from src.env import DVRPEnv
    from src.models import build_model

    device = torch.device(args.device)
    sets = test_sets(args.data, cfg)
    raw = resolve(args.out)
    unc_model = None
    unc_path = resolve("checkpoints/uncertainty.pt")
    if os.path.exists(unc_path):
        unc_model = U.load(unc_path, device)

    def run(act, data, sev, unc_fn=None, latency=False):
        env = DVRPEnv(data, cfg, device=device, severity=sev, unc_fn=unc_fn)
        info = rollout(env, act)
        rows = to_rows(info, data["demand"].shape[1] - 1)
        order = np.argsort(rows["inst"])
        rows = {k: (v[order] if np.ndim(v) else v) for k, v in rows.items()}
        if latency:  # one instance at a time, like a live dispatcher
            sub = D.subset(data, np.arange(min(20, data["demand"].shape[0])))
            env1 = DVRPEnv(sub, cfg, batch_size=1, device=device, severity=sev, unc_fn=unc_fn)
            ms = []
            for _ in range(sub["demand"].shape[0]):
                ms.append(rollout(env1, act)["ms_per_decision"])
                env1._load(torch.ones(1, dtype=torch.bool, device=device))
            rows["ms_per_decision_single"] = float(np.mean(ms))
        return rows

    if "nn" in args.methods:
        for name, (data, sev) in sets.items():
            rows = run(nearest_neighbor_act, data, sev, latency=True)
            save_raw(raw, "nn", 0, name, rows)
            print(f"nn        {name:13s} served {rows['served_pct'].mean():5.1f}%  dist {rows['distance'].mean():6.1f}")

    if "rl" in args.methods:
        for kind in args.models:
            for seed in args.seeds:
                run_dir = resolve(os.path.join(args.runs, args.run_format.format(kind=kind, seed=seed)))
                ck_path = os.path.join(run_dir, f"ckpt_{args.ckpt}.pt")
                if not os.path.exists(ck_path):
                    print(f"skip {kind} seed {seed}: no {ck_path}")
                    continue
                ck = torch.load(ck_path, map_location=device, weights_only=False)
                model = build_model(kind, cfg).to(device).eval()
                model.load_state_dict(ck["model"])
                unc_fn = U.make_unc_fn(unc_model, cfg) if kind == "gat_unc" else None

                def act(env, obs, model=model):
                    logits, _ = model(obs)
                    return logits.argmax(1)

                for name, (data, sev) in sets.items():
                    rows = run(act, data, sev, unc_fn, latency=True)
                    save_raw(raw, kind, seed, name, rows, {"ckpt": args.ckpt, "update": ck["update"],
                                                           "train_minutes": ck.get("train_seconds", 0) / 60})
                    print(f"{kind:9s} s{seed} {name:13s} served {rows['served_pct'].mean():5.1f}%  "
                          f"dist {rows['distance'].mean():6.1f}  (update {ck['update']})")

    if "unc" in args.methods and unc_model is not None:
        test = sets["test"][0]
        rep = {"test": U.calibration(unc_model.cpu(), test, cfg, seed=777),
               "test_traffic": U.calibration(unc_model.cpu(), test, cfg, seed=777,
                                             severity=cfg["data"]["worse_traffic_severity"])}
        with open(os.path.join(raw, "uncertainty_test.json"), "w") as f:
            json.dump(rep, f, indent=1)
        print("uncertainty on test:", {k: (v["coverage"], round(v["calibration_error"], 3)) for k, v in rep.items()})


def eval_ortools(args, cfg):
    from src.baselines import run_ortools
    raw = resolve(args.out)
    for name, (data, sev) in test_sets(args.data, cfg).items():
        t0 = time.time()
        res = run_ortools(data, cfg, severity=sev, time_limit=args.ortools_time, workers=args.workers)
        rows = to_rows(res, data["demand"].shape[1] - 1)
        rows["ms_per_decision_single"] = float(np.mean(rows["ms_per_decision"]))
        save_raw(raw, "ortools", 0, name, rows, {"time_limit_s": args.ortools_time})
        print(f"ortools   {name:13s} served {rows['served_pct'].mean():5.1f}%  dist {rows['distance'].mean():6.1f}"
              f"  ({time.time() - t0:.0f}s)")


def summarize(args):
    raw = resolve(args.out)
    recs = [json.load(open(p)) for p in glob.glob(os.path.join(raw, "*_s*_*.json"))]
    table = []
    for method in ["nn", "ortools", "mlp", "gat", "gat_unc"]:
        for name in SETS:
            rs = [r for r in recs if r["method"] == method and r["set"] == name]
            if not rs:
                continue
            row = {"method": LABELS[method], "key": method, "set": name, "seeds": len(rs)}
            for m in METRICS + ["ms_per_decision_single"]:
                vals = []
                for r in rs:
                    v = r["per_instance"].get(m)
                    if v is None:
                        continue
                    vals.append(float(np.mean(v)))
                if vals:
                    row[m] = float(np.mean(vals))
                    row[m + "_std"] = float(np.std(vals)) if len(vals) > 1 else 0.0
            table.append(row)
    os.makedirs(resolve("results"), exist_ok=True)
    with open(resolve("results/summary.json"), "w") as f:
        json.dump(table, f, indent=1)
    lines = []
    for name in SETS:
        lines += [f"\n### {name}\n", "| Method | seeds | served % | lost % | distance | order-to-delivery (min) | vans used "
                  "| van busy % | ms/decision (batched) | ms/decision (one instance) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for row in [r for r in table if r["set"] == name]:
            def f(m, d=1):
                if m not in row:
                    return "-"
                s = f"{row[m]:.{d}f}"
                return s + (f" ± {row[m + '_std']:.{d}f}" if row["seeds"] > 1 else "")
            lines.append(f"| {row['method']} | {row['seeds']} | {f('served_pct')} | {f('lost_pct')} | {f('distance')} | "
                         f"{f('delivery_time')} | {f('vans_used', 2)} | {f('van_busy_pct')} | "
                         f"{f('ms_per_decision', 3)} | {f('ms_per_decision_single', 2)} |")
    md = "\n".join(lines)
    with open(resolve("results/summary.md"), "w") as f:
        f.write(md + "\n")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/full")
    ap.add_argument("--methods", nargs="*", default=["nn", "rl", "unc"])
    ap.add_argument("--models", nargs="*", default=["mlp", "gat", "gat_unc"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--run-format", default="{kind}_s{seed}")
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/raw")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--ortools-time", type=float, default=0.5)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(None, args.set)
    args.data = resolve(args.data)
    if args.summarize:
        return summarize(args)
    if "ortools" in args.methods:
        eval_ortools(args, cfg)
    if any(m in args.methods for m in ("nn", "rl", "unc")):
        eval_rl_and_nn(args, cfg)


if __name__ == "__main__":
    main()
