"""PPO with action masking on the batched simulator (everything stays on one device)."""
import contextlib
import csv
import os
import time

import numpy as np
import torch

from .baselines import rollout

LOG_FIELDS = ["update", "decisions", "seconds", "decisions_per_s", "policy_loss", "value_loss", "entropy",
              "clip_frac", "episodes", "ep_return", "served_pct", "distance", "val_return", "val_served_pct",
              "val_distance"]


def autocast(device, enabled):
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


class Buffer:
    def __init__(self, T, B, n, A, nf, gf, edim, device):
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=device, dtype=dt)  # noqa: E731
        self.node, self.glob = z(T, B, n, nf), z(T, B, gf)
        self.edge = z(T, B, n, n, edim) if edim else None
        self.mask = z(T, B, A, dt=torch.bool)
        self.exists = z(T, B, n, dt=torch.bool)
        self.loc = z(T, B, dt=torch.long)
        self.act = z(T, B, dt=torch.long)
        self.logp, self.val, self.rew, self.done = z(T, B), z(T, B), z(T, B), z(T, B)
        self.edim = edim

    def put(self, k, obs, a, logp, v):
        self.node[k], self.glob[k] = obs["node"], obs["glob"]
        if self.edge is not None:
            self.edge[k] = obs["edge"][..., : self.edim]
        self.mask[k], self.exists[k], self.loc[k] = obs["mask"], obs["exists"], obs["loc"]
        self.act[k], self.logp[k], self.val[k] = a, logp, v

    def flat(self, idx):
        T, B = self.act.shape
        f = lambda x: x.reshape(T * B, *x.shape[2:])[idx]  # noqa: E731
        obs = {"node": f(self.node), "glob": f(self.glob), "mask": f(self.mask), "exists": f(self.exists),
               "loc": f(self.loc)}
        obs["edge"] = f(self.edge) if self.edge is not None else None
        return obs


class PPO:
    def __init__(self, model, env, cfg, run_dir, val_env_fn=None, uploader=None, seed=0, log=print):
        self.model, self.env, self.cfg = model, env, cfg
        self.C = cfg["ppo"]
        self.device = env.device
        self.run_dir = run_dir
        self.val_env_fn = val_env_fn
        self.uploader = uploader
        self.log = log
        self.seed = seed
        self.opt = torch.optim.Adam(model.parameters(), lr=self.C["lr"], eps=1e-5)
        self.update = 0
        self.best_val = -float("inf")
        self.history = []
        self.decisions = 0
        self.train_seconds = 0.0
        self.bf16 = bool(self.C.get("bf16")) and self.device.type == "cuda"
        self.fwd = torch.compile(model) if self.C.get("compile") else model
        obs = env.observe()
        self.buf = Buffer(self.C["rollout_steps"], env.B, env.n, env.A, obs["node"].shape[-1],
                          obs["glob"].shape[-1], model.uses_edges, self.device)
        self.obs = obs
        os.makedirs(run_dir, exist_ok=True)

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def collect(self):
        buf, env = self.buf, self.env
        obs = self.obs
        for k in range(self.C["rollout_steps"]):
            with autocast(self.device, self.bf16):
                logits, v = self.fwd(obs)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            buf.put(k, obs, a, dist.log_prob(a), v)
            r, done = env.step(a)
            buf.rew[k], buf.done[k] = r.float(), done.float()
            obs = env.observe()
        with autocast(self.device, self.bf16):
            _, last_v = self.fwd(obs)
        self.obs = obs
        # GAE
        C = self.C
        adv = torch.zeros_like(buf.rew)
        gae = torch.zeros_like(last_v)
        for k in reversed(range(C["rollout_steps"])):
            nv = last_v if k == C["rollout_steps"] - 1 else buf.val[k + 1]
            nonterm = 1.0 - buf.done[k]
            delta = buf.rew[k] + C["gamma"] * nv * nonterm - buf.val[k]
            gae = delta + C["gamma"] * C["gae_lambda"] * nonterm * gae
            adv[k] = gae
        self.adv, self.ret = adv, adv + buf.val
        self.decisions += buf.act.numel()

    # ------------------------------------------------------------------- update
    def learn(self):
        C, buf = self.C, self.buf
        total = buf.act.numel()
        adv = self.adv.flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ret, old_logp, act = self.ret.flatten(), buf.logp.flatten(), buf.act.flatten()
        frac = min(1.0, self.update / max(1, C["total_updates"]))
        for g in self.opt.param_groups:
            g["lr"] = C["lr"] * (1.0 - 0.9 * frac)
        stats = []
        for _ in range(C["epochs"]):
            perm = torch.randperm(total, device=self.device)
            for s in range(0, total, C["minibatch_size"]):
                idx = perm[s:s + C["minibatch_size"]]
                obs = buf.flat(idx)
                with autocast(self.device, self.bf16):
                    logits, v = self.fwd(obs)
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(act[idx])
                ratio = torch.exp(logp - old_logp[idx])
                a = adv[idx]
                pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - C["clip"], 1 + C["clip"]) * a).mean()
                vl = 0.5 * ((v - ret[idx]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pg + C["value_coef"] * vl - C["entropy_coef"] * ent
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), C["max_grad_norm"])
                self.opt.step()
                stats.append(torch.stack([pg.detach(), vl.detach(), ent.detach(),
                                          ((ratio - 1).abs() > C["clip"]).float().mean().detach()]))
        s = torch.stack(stats).mean(0).tolist()
        return dict(policy_loss=s[0], value_loss=s[1], entropy=s[2], clip_frac=s[3])

    # --------------------------------------------------------------- validation
    @torch.no_grad()
    def validate(self):
        if self.val_env_fn is None:
            return {}
        env = self.val_env_fn()
        self.model.eval()

        def act(env_, obs):
            with autocast(self.device, self.bf16):
                logits, _ = self.model(obs)
            return logits.argmax(1)

        info = rollout(env, act)
        self.model.train()
        return {"val_return": float(info["return"].mean()), "val_served_pct": float(info["served_pct"].mean()),
                "val_distance": float(info["distance"].mean())}

    # --------------------------------------------------------------- checkpoint
    def state(self):
        return {"model": self.model.state_dict(), "opt": self.opt.state_dict(), "update": self.update,
                "best_val": self.best_val, "history": self.history, "decisions": self.decisions,
                "train_seconds": self.train_seconds, "seed": self.seed,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
                "env_gen": self.env.gen.get_state(), "config": self.cfg}

    def save(self, name="ckpt_last.pt", upload=True):
        path = os.path.join(self.run_dir, name)
        tmp = path + ".tmp"
        torch.save(self.state(), tmp)
        os.replace(tmp, path)
        if upload and self.uploader is not None:
            self.uploader.upload(path, name)
        return path

    def load(self, path):
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.update, self.best_val = ck["update"], ck["best_val"]
        self.history, self.decisions = ck["history"], ck["decisions"]
        self.train_seconds = ck.get("train_seconds", 0.0)
        torch.set_rng_state(ck["torch_rng"].cpu())
        if ck.get("cuda_rng") is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        self.env.gen.set_state(ck["env_gen"].to(self.env.gen.get_state().device))
        self.env.reset()
        self.obs = self.env.observe()

    # --------------------------------------------------------------------- loop
    def train(self, time_limit_s=None, stop_after=None):
        C = self.C
        t_start = time.time()
        log_path = os.path.join(self.run_dir, "log.csv")
        while self.update < C["total_updates"]:
            if time_limit_s is not None and time.time() - t_start > time_limit_s:
                self.log(f"time limit reached at update {self.update}")
                break
            if stop_after is not None and self.update >= stop_after:
                self.log(f"stopping early at update {self.update} (test of stop/resume)")
                break
            t0 = time.time()
            self.collect()
            ep = self.env.pop_finished()
            st = self.learn()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            self.train_seconds += dt
            self.update += 1
            row = {"update": self.update, "decisions": self.decisions, "seconds": round(self.train_seconds, 1),
                   "decisions_per_s": round(self.buf.act.numel() / dt, 1), **{k: round(v, 5) for k, v in st.items()}}
            if ep is not None:
                row.update(episodes=len(ep["return"]), ep_return=float(ep["return"].mean()),
                           served_pct=float(ep["served_pct"].mean()), distance=float(ep["distance"].mean()))
            if self.update % C["eval_every"] == 0 or self.update == C["total_updates"]:
                row.update(self.validate())
                if row.get("val_return", -1e9) > self.best_val:
                    self.best_val = row["val_return"]
                    self.save("ckpt_best.pt")
            self.history.append(row)
            self.log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
            new = not os.path.exists(log_path)
            with open(log_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerow(row)
            if self.update % C["ckpt_every"] == 0:
                self.save("ckpt_last.pt")
        self.save("ckpt_last.pt")
        return self.history
