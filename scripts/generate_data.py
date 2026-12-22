"""Generate the synthetic Solomon-style dataset, check it, plot examples, and
optionally upload it to a private Hugging Face dataset repo.

  python scripts/generate_data.py --scale 0.05          # 5% dataset
  python scripts/generate_data.py --scale 1 --upload    # full dataset + upload
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from src import data as D  # noqa: E402
from src.config import load_config, resolve  # noqa: E402


def data_dir(cfg, scale):
    tag = "full" if scale >= 1 else f"s{int(round(scale * 100)):02d}"
    return resolve(os.path.join(cfg["data"]["dir"], tag))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    scale = args.scale if args.scale is not None else cfg["data"]["scale"]
    out = data_dir(cfg, scale)
    os.makedirs(out, exist_ok=True)
    seeds = cfg["data"]["seeds"]

    splits = {}
    for name, size in cfg["data"]["sizes"].items():
        num = max(3, int(round(size * scale)))
        t0 = time.time()
        splits[name] = D.generate(num, cfg, seeds[name])
        print(f"{name:10s} {num:7d} instances  ({time.time() - t0:.1f}s)")
    n_more = cfg["data"]["more_orders_customers"]
    num = max(3, int(round(cfg["data"]["sizes"]["test"] * scale)))
    splits["test_more"] = D.generate(num, cfg, seeds["test_more"], num_customers=n_more)
    print(f"{'test_more':10s} {num:7d} instances  ({n_more} customers, harder test)")

    report = {"scale": scale, "num_customers": cfg["problem"]["num_customers"], "splits": {}}
    all_ok = True
    for name, d in splits.items():
        checks = D.check_dataset(d, cfg)
        report["splits"][name] = {k: {"passed": v[0], "detail": str(v[1])} for k, v in checks.items()}
        bad = [k for k, v in checks.items() if not v[0]]
        all_ok &= not bad
        print(f"[{name}] {len(checks) - len(bad)}/{len(checks)} checks passed" + (f"  FAILED: {bad}" if bad else ""))

    # splits must not share instances or traffic seeds
    hashes = {k: D.instance_hashes(v) for k, v in splits.items()}
    seedsets = {k: set(v["traffic_seed"].tolist()) for k, v in splits.items()}
    names = list(splits)
    overlap = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            x, y = names[a], names[b]
            overlap[f"{x}/{y}"] = (len(hashes[x] & hashes[y]), len(seedsets[x] & seedsets[y]))
    disjoint = all(v == (0, 0) for v in overlap.values())
    all_ok &= disjoint
    print("splits disjoint (instances, traffic seeds):", "yes" if disjoint else overlap)
    report["splits_disjoint"] = disjoint
    report["all_passed"] = bool(all_ok)

    for name, d in splits.items():
        D.save_split(d, os.path.join(out, f"{name}.npz"))
    for k in range(3):  # a few instances in Solomon's text format
        i = int(np.flatnonzero(splits["test"]["cls"] == k)[0])
        D.write_solomon(splits["test"], i, os.path.join(out, "solomon_txt", f"{D.CLASS_NAMES[k]}_{i}.txt"),
                        cfg["problem"]["num_vans"], cfg["problem"]["van_capacity"])
    with open(os.path.join(out, "checks.json"), "w") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)

    from src.viz import plot_examples
    fig_dir = resolve("results/figures")
    os.makedirs(fig_dir, exist_ok=True)
    plot_examples(splits["train"], cfg, rng_seed=int(time.time()) % 1000,
                  path=os.path.join(fig_dir, f"examples_{os.path.basename(out)}.png"))
    print("saved to", out, "| all checks passed:", all_ok)

    if args.upload:
        if not all_ok:
            sys.exit("not uploading: checks failed")
        from src.storage import upload_dataset
        url = upload_dataset(out, cfg, tag=os.path.basename(out))
        print("uploaded:", url)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
