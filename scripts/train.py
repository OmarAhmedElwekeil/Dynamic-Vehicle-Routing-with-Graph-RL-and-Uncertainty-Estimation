"""Train one model from the terminal.

  python scripts/train.py --model uncertainty --data data/s05        # the 5-network ensemble
  python scripts/train.py --model gat_unc --seed 1 --data data/s05 --time-limit 10
  python scripts/train.py --model gat --seed 1 --resume              # continue after a stop
Models: mlp | gat | gat_unc | uncertainty
Checkpoints go to runs/<model>_s<seed>/ and, with --hf, to a private HF model repo.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src import data as D  # noqa: E402
from src import uncertainty as U  # noqa: E402
from src.config import load_config, resolve  # noqa: E402
from src.env import DVRPEnv  # noqa: E402
from src.models import build_model, count_params  # noqa: E402
from src.ppo import PPO  # noqa: E402


def logger(path):
    f = open(path, "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()

    return log


def train_uncertainty(args, cfg, device):
    out = resolve("checkpoints")
    os.makedirs(out, exist_ok=True)
    log = logger(os.path.join(out, "uncertainty.log"))
    train = D.load_split(os.path.join(args.data, "train.npz"))
    val = D.load_split(os.path.join(args.data, "val.npz"))
    log(f"training {cfg['uncertainty']['members']}-network ensemble on {len(train['demand'])} training instances")
    model = U.train_ensemble(train, cfg, seed=args.seed, device=device, log=log)
    U.save(model.cpu(), os.path.join(out, "uncertainty.pt"))
    report = {"validation": U.calibration(model.cpu(), val, cfg),
              "validation_worse_traffic": U.calibration(model.cpu(), val, cfg,
                                                        severity=cfg["data"]["worse_traffic_severity"])}
    with open(os.path.join(out, "uncertainty_calibration.json"), "w") as f:
        json.dump(report, f, indent=1)
    for k, v in report.items():
        log(f"{k}: coverage {v['coverage']}  calib.error {v['calibration_error']:.3f}  nll {v['nll']:.3f}  "
            f"corr(std,|err|) {v['corr_std_vs_abs_error']:.2f}")
    if args.hf:
        from src.storage import CheckpointUploader
        up = CheckpointUploader(cfg, "uncertainty")
        up.upload(os.path.join(out, "uncertainty.pt"))
        up.upload(os.path.join(out, "uncertainty_calibration.json"))
        errs = up.wait()
        log("uploaded uncertainty model to HF" + (f" with errors {errs}" if errs else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["mlp", "gat", "gat_unc", "uncertainty"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", default="data/s05")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--time-limit", type=float, default=None, help="minutes")
    ap.add_argument("--stop-after", type=int, default=None, help="stop after this many updates (testing)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--hf", action="store_true", help="upload checkpoints to a private HF model repo")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(None, args.set)
    if args.threads:
        torch.set_num_threads(args.threads)
    args.data = resolve(args.data)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.model == "uncertainty":
        return train_uncertainty(args, cfg, device)

    run = args.run_name or f"{args.model}_s{args.seed}"
    run_dir = resolve(os.path.join("runs", run))
    os.makedirs(run_dir, exist_ok=True)
    log = logger(os.path.join(run_dir, "train.log"))
    train = D.load_split(os.path.join(args.data, "train.npz"))
    val = D.load_split(os.path.join(args.data, "val.npz"))

    unc_fn = None
    if args.model == "gat_unc":
        unc_path = resolve("checkpoints/uncertainty.pt")
        if not os.path.exists(unc_path) and args.hf:
            from src.storage import download_checkpoint
            download_checkpoint(cfg, "uncertainty", "uncertainty.pt", resolve("checkpoints/hf"))
            os.replace(resolve("checkpoints/hf/uncertainty/uncertainty.pt"), unc_path)
        unc_fn = U.make_unc_fn(U.load(unc_path, device), cfg)

    env = DVRPEnv(train, cfg, batch_size=cfg["ppo"]["num_envs"], device=device, auto_reset=True,
                  sample_seed=args.seed, unc_fn=unc_fn)

    def val_env():
        return DVRPEnv(val, cfg, device=device, unc_fn=unc_fn)

    model = build_model(args.model, cfg).to(device)
    uploader = None
    if args.hf:
        from src.storage import CheckpointUploader
        uploader = CheckpointUploader(cfg, run)
    ppo = PPO(model, env, cfg, run_dir, val_env_fn=val_env, uploader=uploader, seed=args.seed, log=log)

    if args.resume:
        path = os.path.join(run_dir, "ckpt_last.pt")
        if not os.path.exists(path) and args.hf:
            from src.storage import download_checkpoint
            try:
                got = download_checkpoint(cfg, run, "ckpt_last.pt", resolve("runs/_hf"))
                os.replace(got, path)
            except Exception as ex:
                log(f"no checkpoint on HF to resume from ({type(ex).__name__})")
        if os.path.exists(path):
            ppo.load(path)
            log(f"resumed {run} from update {ppo.update}")
        else:
            log("nothing to resume, starting fresh")

    log(f"run {run}: model {args.model}, {count_params(model):,} parameters, device {device}, "
        f"{len(train['demand'])} train instances, {cfg['ppo']['num_envs']} envs x {cfg['ppo']['rollout_steps']} steps, "
        f"target {cfg['ppo']['total_updates']} updates, bf16={cfg['ppo']['bf16']}, compile={cfg['ppo']['compile']}")
    ppo.train(time_limit_s=args.time_limit * 60 if args.time_limit else None, stop_after=args.stop_after)
    if uploader is not None:
        errs = uploader.wait()
        log("checkpoints uploaded to HF" + (f" with errors: {errs}" if errs else ""))
    log(f"done: update {ppo.update}, best val return {ppo.best_val:.4f}, {ppo.train_seconds / 60:.1f} min")


if __name__ == "__main__":
    main()
