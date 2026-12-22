"""Actor-critic policies.

  mlp      : per-node MLP + pooling, no graph message passing, no edge features
  gat      : graph attention (GATv2-style) with edge features
             [expected travel time, distance]
  gat_unc  : same GAT + uncertainty edge features
             [ensemble average std, ensemble disagreement]

All three get the same node features (including the expected travel time from
the deciding van to every node) and share the same pointer decoder, so the
only differences are the encoder and the uncertainty inputs. The MLP width is
chosen so that its parameter count matches the GAT.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import EDGE_FEATURES, GLOBAL_FEATURES, NODE_FEATURES

NF, GF = len(NODE_FEATURES), len(GLOBAL_FEATURES)


def mlp(i, h, o, layers=2):
    mods, d = [], i
    for _ in range(layers - 1):
        mods += [nn.Linear(d, h), nn.ReLU()]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


class PointerDecoder(nn.Module):
    """Scores every node (kitchen + customers) and the wait action, plus a value."""

    def __init__(self, d):
        super().__init__()
        self.d = d
        self.ctx = mlp(3 * d, d, d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.wait = mlp(d, d, 1)
        self.value = mlp(d, d, 1)

    def forward(self, h, g, loc, exists, mask):
        B = h.shape[0]
        ar = torch.arange(B, device=h.device)
        ex = exists.to(h.dtype)[..., None]
        pool = (h * ex).sum(1) / ex.sum(1).clamp(min=1)
        c = self.ctx(torch.cat([h[ar, loc], pool, g], -1))
        score = (self.q(c)[:, None, :] * self.k(h)).sum(-1) / math.sqrt(self.d)
        logits = torch.cat([10 * torch.tanh(score), self.wait(c)], 1).float()
        logits = logits.masked_fill(~mask, -1e9)
        return logits, self.value(c).squeeze(-1).float()


class MLPPolicy(nn.Module):
    uses_edges = 0

    def __init__(self, d):
        super().__init__()
        self.node = mlp(NF, d, d, layers=3)
        self.glob = mlp(GF, d, d)
        self.dec = PointerDecoder(d)

    def forward(self, obs):
        h = self.node(obs["node"])
        return self.dec(h, self.glob(obs["glob"]), obs["loc"], obs["exists"], obs["mask"])


class GATLayer(nn.Module):
    def __init__(self, d, heads, edim):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ws = nn.Linear(d, d)
        self.wt = nn.Linear(d, d, bias=False)
        self.we = nn.Linear(edim, d, bias=False)
        self.att = nn.Parameter(torch.randn(heads, self.dh) / math.sqrt(self.dh))
        self.wv = nn.Linear(d, d)
        self.wo = nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = mlp(d, 2 * d, d)

    def forward(self, x, e, key_mask):
        B, n, d = x.shape
        z = F.leaky_relu(self.ws(x)[:, :, None] + self.wt(x)[:, None, :] + self.we(e), 0.2)
        score = (z.view(B, n, n, self.h, self.dh) * self.att).sum(-1)          # (B, n, n, heads)
        score = score.masked_fill(~key_mask[:, None, :, None], -1e4)
        a = torch.softmax(score.float(), 2).to(x.dtype)
        v = self.wv(x).view(B, n, self.h, self.dh)
        msg = torch.einsum("bijh,bjhd->bihd", a, v).reshape(B, n, d)
        x = self.n1(x + self.wo(msg))
        return self.n2(x + self.ff(x))


class GATPolicy(nn.Module):
    def __init__(self, d, heads, layers, use_uncertainty):
        super().__init__()
        self.uses_edges = 4 if use_uncertainty else 2
        self.inp = nn.Linear(NF, d)
        self.glob = mlp(GF, d, d)
        self.layers = nn.ModuleList([GATLayer(d, heads, self.uses_edges) for _ in range(layers)])
        self.dec = PointerDecoder(d)

    def forward(self, obs):
        x = self.inp(obs["node"])
        e = obs["edge"][..., : self.uses_edges].to(x.dtype)
        key_mask = obs["exists"]
        for layer in self.layers:
            x = layer(x, e, key_mask)
        return self.dec(x, self.glob(obs["glob"]), obs["loc"], obs["exists"], obs["mask"])


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def build_model(kind, cfg):
    M = cfg["model"]
    if kind in ("gat", "gat_unc"):
        return GATPolicy(M["dim"], M["heads"], M["layers"], kind == "gat_unc")
    if kind == "mlp":
        target = count_params(GATPolicy(M["dim"], M["heads"], M["layers"], False))
        best = min(range(32, 513, 4), key=lambda w: abs(count_params(MLPPolicy(w)) - target))
        return MLPPolicy(best)
    raise ValueError(kind)


assert EDGE_FEATURES[:2] == ["exp_tt", "dist"]
