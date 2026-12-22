"""Deep ensemble of 5 small networks that predict the mean and variance of
travel time on a road at a departure time. Trained on training instances only.

Model 3 receives, for every road at the current time bucket,
  * the average predicted std        (aleatoric: how noisy the road is)
  * the std of the 5 predicted means (epistemic: how much the networks disagree)
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as D

IN_DIM = 9
UNC_SCALE = 30.0  # minutes; edge features are std / UNC_SCALE


def features(ci, cj, t, tcfg, horizon):
    """ci, cj (..., 2) coordinates; t (...) departure time. torch tensors."""
    d = torch.sqrt(((ci - cj) ** 2).sum(-1))
    bump = torch.zeros_like(t)
    for p in tcfg["rush_peaks"]:
        bump = bump + torch.exp(-0.5 * ((t - p) / tcfg["rush_width"]) ** 2)
    ett = d * (1 + tcfg["rush_amp"] * bump)
    mid = 0.5 * (ci + cj)
    return torch.cat([ci / 100, cj / 100, mid / 100, (d / 100)[..., None], (t / horizon)[..., None],
                      (ett / 100)[..., None]], -1)


class Ensemble(nn.Module):
    def __init__(self, members=5, hidden=64):
        super().__init__()
        self.M = members

        def w(i, o):
            return nn.Parameter(torch.randn(members, i, o) * math.sqrt(2.0 / i))

        self.w1, self.b1 = w(IN_DIM, hidden), nn.Parameter(torch.zeros(members, 1, hidden))
        self.w2, self.b2 = w(hidden, hidden), nn.Parameter(torch.zeros(members, 1, hidden))
        self.w3, self.b3 = w(hidden, 2), nn.Parameter(torch.zeros(members, 1, 2))

    def forward(self, x):
        """x (P, IN) shared by all members, or (M, P, IN). Returns mean, var (M, P) in minutes/100."""
        if x.dim() == 2:
            h = torch.einsum("pi,mih->mph", x, self.w1) + self.b1
        else:
            h = torch.einsum("mpi,mih->mph", x, self.w1) + self.b1
        h = F.relu(h)
        h = F.relu(torch.bmm(h, self.w2) + self.b2)
        out = torch.bmm(h, self.w3) + self.b3
        return out[..., 0], F.softplus(out[..., 1]) + 1e-5


def sample_pairs(data, cfg, num, seed, severity=1.0):
    """Random (road, departure time) samples with realised travel times."""
    P, T = cfg["problem"], cfg["traffic"]
    rng = np.random.default_rng(seed)
    inst = rng.integers(0, data["demand"].shape[0], num)
    n = data["demand"].shape[1]
    i = rng.integers(0, n, num)
    j = (i + rng.integers(1, n, num)) % n
    t = rng.uniform(0, P["horizon"], num)
    c = data["coords"].astype(np.float64)
    ci, cj = c[inst, i], c[inst, j]
    dist = np.sqrt(((ci - cj) ** 2).sum(-1))
    mx, my = 0.5 * (ci[:, 0] + cj[:, 0]), 0.5 * (ci[:, 1] + cj[:, 1])
    sig = T["sigma_base"] + T["sigma_risk"] * D.risk_np(mx, my, T)
    y = D.actual_tt_np(dist, sig, t, data["traffic_seed"][inst], i, j, T, P["horizon"], severity)
    return ci, cj, t, y


def train_ensemble(data, cfg, seed=0, device="cpu", log=print):
    U, P, T = cfg["uncertainty"], cfg["problem"], cfg["traffic"]
    torch.manual_seed(seed)
    ci, cj, t, y = sample_pairs(data, cfg, U["samples"], seed)
    tt = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    x = features(tt(ci), tt(cj), tt(t), T, P["horizon"])
    y = tt(y) / 100
    model = Ensemble(U["members"], U["hidden"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=U["lr"])
    N, bs, M = len(y), U["batch_size"], U["members"]
    steps = U["epochs"] * N // bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device=device).manual_seed(seed)
    for step in range(steps):
        idx = torch.randint(0, N, (M, bs), device=device, generator=g)  # each member its own batch
        mean, var = model(x[idx])
        loss = F.gaussian_nll_loss(mean, y[idx], var)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % max(1, steps // 6) == 0 or step == steps - 1:
            log(f"  ensemble step {step:5d}/{steps}  nll {loss.item():.4f}")
    return model.eval()


@torch.no_grad()
def predict(model, ci, cj, t, tcfg, horizon, chunk=200000):
    x = features(ci, cj, t, tcfg, horizon).reshape(-1, IN_DIM)
    means, vars_ = [], []
    for k in range(0, x.shape[0], chunk):
        m, v = model(x[k:k + chunk])
        means.append(m)
        vars_.append(v)
    shape = (model.M,) + tuple(ci.shape[:-1])
    return torch.cat(means, 1).reshape(shape) * 100, torch.cat(vars_, 1).reshape(shape) * 1e4  # minutes


def make_unc_fn(model, cfg):
    """Returns f(coords (k, n, 2)) -> (k, buckets, n, n, 2) edge features."""
    P, T = cfg["problem"], cfg["traffic"]
    K, H = T["buckets"], float(P["horizon"])

    @torch.no_grad()
    def fn(coords):
        coords = coords.float()
        k, n, _ = coords.shape
        tb = (torch.arange(K, device=coords.device, dtype=torch.float32) + 0.5) * H / K
        ci = coords[:, None, :, None, :].expand(k, K, n, n, 2)
        cj = coords[:, None, None, :, :].expand(k, K, n, n, 2)
        t = tb[None, :, None, None].expand(k, K, n, n)
        mean, var = predict(model, ci, cj, t, T, H)
        out = torch.stack([var.mean(0).sqrt(), mean.std(0, unbiased=False)], -1) / UNC_SCALE
        eye = torch.eye(n, dtype=torch.bool, device=coords.device)
        return out.masked_fill(eye[None, None, :, :, None], 0.0)

    return fn


@torch.no_grad()
def calibration(model, data, cfg, num=50000, seed=123, severity=1.0):
    """How well the predicted uncertainty matches reality on held-out instances."""
    P, T = cfg["problem"], cfg["traffic"]
    ci, cj, t, y = sample_pairs(data, cfg, num, seed, severity)
    tt = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    mean, var = predict(model, tt(ci), tt(cj), tt(t), T, P["horizon"])
    mu = mean.mean(0)
    total = var.mean(0) + mean.var(0, unbiased=False)
    y = tt(y)
    z = (y - mu) / total.sqrt()
    out = {"severity": severity, "samples": num,
           "nll": float(0.5 * (torch.log(2 * math.pi * total) + z ** 2).mean()),
           "mae_minutes": float((y - mu).abs().mean()),
           "mean_pred_std": float(total.sqrt().mean()),
           "mean_disagreement_std": float(mean.std(0, unbiased=False).mean()),
           "corr_std_vs_abs_error": float(np.corrcoef(total.sqrt().numpy(), (y - mu).abs().numpy())[0, 1])}
    cover = {}
    for p in [0.5, 0.8, 0.9, 0.95]:
        q = math.sqrt(2) * torch.erfinv(torch.tensor(p)).item()
        cover[str(p)] = float((z.abs() <= q).float().mean())
    out["coverage"] = cover
    out["calibration_error"] = float(np.mean([abs(float(k) - v) for k, v in cover.items()]))
    return out


def save(model, path):
    torch.save({"state": model.state_dict(), "members": model.M, "hidden": model.w1.shape[-1]}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    m = Ensemble(ck["members"], ck["hidden"]).to(device)
    m.load_state_dict(ck["state"])
    return m.eval()
