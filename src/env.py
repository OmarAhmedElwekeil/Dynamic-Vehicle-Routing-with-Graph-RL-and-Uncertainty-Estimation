"""Batched, fully vectorised dynamic VRP simulator in PyTorch.

Every environment in the batch makes exactly one decision per step: the van
that becomes free first (ties -> lowest van index) chooses
  action 0        go to the kitchen and refill,
  action 1..N     drive to customer j,
  action N+1      wait (decide again after `wait_time`, or when the next order appears).
There are no Python loops over environments, customers or vans.

What a policy can see (`observe()`): orders that have appeared, the kitchen,
expected travel times, van stocks and where the other vans are heading with
their *expected* free times. It never sees hidden orders, realised travel
times or the traffic seed. A van's outcome (served / lost) is only shown once
its arrival time has passed.
"""
import math

import numpy as np
import torch

from . import data as D

M32 = 0xFFFFFFFF

# node feature layout (also used by models.py)
NODE_FEATURES = [
    "x", "y", "demand", "tw_start_rel", "tw_end_rel", "is_depot", "open", "assigned", "served", "lost",
    "hidden", "exp_tt_from_van", "slack", "fits_stock", "feasible", "vans_heading", "vans_eta",
]
GLOBAL_FEATURES = ["time", "stock", "hidden_share", "open_share", "served_share", "lost_share",
                   "van_at_depot", "others_free_in", "others_stock"]
EDGE_FEATURES = ["exp_tt", "dist", "unc_std", "unc_disagreement"]


def _mix(x):
    x = (((x >> 16) ^ x) * 0x45D9F3B) & M32
    x = (((x >> 16) ^ x) * 0x45D9F3B) & M32
    return ((x >> 16) ^ x) & M32


def hash_normal(seed, i, j, b):
    """Torch twin of data.hash_normal_np (int64 tensors in, float64 out)."""
    h = _mix(seed & M32)
    h = _mix(h ^ i)
    h = _mix(h ^ (j + 1024))
    h = _mix(h ^ (b + 65536))
    u1 = (_mix(h ^ 0x9E3779B9).double() + 0.5) / 4294967296.0
    u2 = (_mix(h ^ 0x7F4A7C15).double() + 0.5) / 4294967296.0
    return torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * math.pi * u2)


def rush(t, tcfg, severity=1.0):
    bump = torch.zeros_like(t)
    for p in tcfg["rush_peaks"]:
        bump = bump + torch.exp(-0.5 * ((t - p) / tcfg["rush_width"]) ** 2)
    return 1.0 + severity * tcfg["rush_amp"] * bump


def to_torch(data, device):
    """numpy dataset dict -> dict of torch tensors on `device`."""
    out = {}
    for k, v in data.items():
        if k == "traffic_seed":
            out[k] = torch.as_tensor(v.astype(np.int64), device=device)
        elif k == "cls":
            out[k] = torch.as_tensor(v.astype(np.int64), device=device)
        else:
            out[k] = torch.as_tensor(v.astype(np.float32), device=device)
    return out


class DVRPEnv:
    def __init__(self, data, cfg, batch_size=None, device="cpu", dtype=torch.float32, severity=1.0,
                 auto_reset=False, sample_seed=0, unc_fn=None, record=False):
        """data: numpy dict (see data.py). If auto_reset is False the batch holds
        instances 0..batch_size-1 in order and finished envs stay finished."""
        self.cfg, self.P, self.T, self.E = cfg, cfg["problem"], cfg["traffic"], cfg["env"]
        self.device, self.dtype = torch.device(device), dtype
        self.severity = float(severity)
        self.data = to_torch(data, self.device)
        self.num_instances, self.n = self.data["demand"].shape
        self.N = self.n - 1
        self.V = self.P["num_vans"]
        self.Q = float(self.P["van_capacity"])
        self.H = float(self.P["horizon"])
        self.B = int(batch_size or self.num_instances)
        self.A = self.n + 1  # kitchen, customers, wait
        self.WAIT = self.n
        self.auto_reset = auto_reset
        self.unc_fn = unc_fn
        self.record = record
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(sample_seed)
        self._next_seq = 0
        self.ar = torch.arange(self.B, device=self.device)
        self.arn = torch.arange(self.n, device=self.device)
        self.finished_info = []
        self.reset()

    # ------------------------------------------------------------------ setup
    def _pick_instances(self, count):
        if self.auto_reset:
            return torch.randint(0, self.num_instances, (count,), device=self.device, generator=self.gen)
        idx = torch.arange(self._next_seq, self._next_seq + count, device=self.device) % self.num_instances
        self._next_seq += count
        return idx

    def reset(self):
        B, n, V, dev, dt = self.B, self.n, self.V, self.device, self.dtype
        z = lambda *s, d=dt: torch.zeros(*s, device=dev, dtype=d)  # noqa: E731
        self.inst = torch.zeros(B, dtype=torch.long, device=dev)
        self.coords, self.dist, self.sig = z(B, n, 2), z(B, n, n), z(B, n, n, d=torch.float64)
        self.dem, self.e, self.l, self.s, self.r = z(B, n), z(B, n), z(B, n), z(B, n), z(B, n)
        self.seed = torch.zeros(B, dtype=torch.long, device=dev)
        self.t = z(B)
        self.van_loc = torch.zeros(B, V, dtype=torch.long, device=dev)
        self.van_free = z(B, V, d=torch.float64)
        self.van_free_exp = z(B, V)
        self.van_stock = z(B, V)
        self.van_busy = z(B, V)
        self.van_served = z(B, V)
        self.cur = torch.zeros(B, dtype=torch.long, device=dev)
        self.assigned = torch.zeros(B, n, dtype=torch.bool, device=dev)
        self.served = torch.zeros(B, n, dtype=torch.bool, device=dev)
        self.lost = torch.zeros(B, n, dtype=torch.bool, device=dev)
        self.done_time = z(B, n)
        self.deliver_time = z(B, n)
        self.dist_total = z(B)
        self.ret = z(B)
        self.steps = torch.zeros(B, dtype=torch.long, device=dev)
        self.done = torch.zeros(B, dtype=torch.bool, device=dev)
        self.unc = None
        self.traj = [] if self.record else None
        self._load(torch.ones(B, dtype=torch.bool, device=dev))

    def _load(self, which):
        """(Re)start the environments where `which` is True with new instances."""
        idx_env = which.nonzero(as_tuple=True)[0]
        k = idx_env.numel()
        if k == 0:
            return
        inst = self._pick_instances(k)
        d = self.data
        dt = self.dtype
        coords = d["coords"][inst].to(dt)
        self.inst[idx_env] = inst
        self.coords[idx_env] = coords
        diff = coords[:, :, None, :] - coords[:, None, :, :]
        self.dist[idx_env] = torch.sqrt((diff.double() ** 2).sum(-1)).to(dt)
        mx = 0.5 * (coords[:, :, None, 0] + coords[:, None, :, 0]).double()
        my = 0.5 * (coords[:, :, None, 1] + coords[:, None, :, 1]).double()
        risk = torch.zeros_like(mx)
        for zx, zy, zr in self.T["risk_zones"]:
            risk = torch.maximum(risk, torch.exp(-0.5 * ((mx - zx) ** 2 + (my - zy) ** 2) / zr ** 2))
        self.sig[idx_env] = self.T["sigma_base"] + self.T["sigma_risk"] * risk
        self.dem[idx_env] = d["demand"][inst].to(dt)
        self.e[idx_env] = d["tw_start"][inst].to(dt)
        self.l[idx_env] = d["tw_end"][inst].to(dt)
        self.s[idx_env] = d["service"][inst].to(dt)
        self.r[idx_env] = d["release"][inst].to(dt)
        self.seed[idx_env] = d["traffic_seed"][inst]
        self.t[idx_env] = 0
        self.van_loc[idx_env] = 0
        self.van_free[idx_env] = 0
        self.van_free_exp[idx_env] = 0
        self.van_stock[idx_env] = self.Q
        self.van_busy[idx_env] = 0
        self.van_served[idx_env] = 0
        self.cur[idx_env] = 0
        self.assigned[idx_env] = False
        self.assigned[idx_env, 0] = True  # the kitchen is never an order
        self.served[idx_env] = False
        self.lost[idx_env] = False
        self.done_time[idx_env] = 0
        self.deliver_time[idx_env] = 0
        self.dist_total[idx_env] = 0
        self.ret[idx_env] = 0
        self.steps[idx_env] = 0
        self.done[idx_env] = False
        if self.unc_fn is not None:
            table = self.unc_fn(coords)  # (k, buckets, n, n, 2)
            if self.unc is None:
                self.unc = torch.zeros((self.B,) + tuple(table.shape[1:]), device=self.device, dtype=dt)
            self.unc[idx_env] = table.to(dt)

    # ------------------------------------------------------------- helpers
    def visible(self):
        return self.r <= self.t[:, None]

    def open_orders(self):
        return self.visible() & ~self.assigned

    def expected_tt_from(self, loc):
        """Expected travel time from node loc (B,) to every node at time t: (B, n)."""
        d = self.dist[self.ar, loc]
        return d * rush(self.t, self.T)[:, None]

    def cur_state(self):
        loc = self.van_loc[self.ar, self.cur]
        stock = self.van_stock[self.ar, self.cur]
        return loc, stock

    def action_mask(self):
        loc, stock = self.cur_state()
        ett = self.expected_tt_from(loc)
        cust = self.open_orders() & (self.dem <= stock[:, None]) & (self.t[:, None] + ett <= self.l)
        cust[:, 0] = ~((loc == 0) & (stock >= self.Q))  # kitchen: refill unless already full there
        wait = torch.ones(self.B, 1, dtype=torch.bool, device=self.device)
        return torch.cat([cust, wait], 1)

    # ---------------------------------------------------------------- step
    def step(self, action):
        """action (B,) long. Returns reward (B,), done (B,) for the step just taken.
        With auto_reset, finished envs restart and their episode stats go to
        self.finished_info."""
        B, ar, dt = self.B, self.ar, self.dtype
        active = ~self.done
        action = torch.where(active, action, torch.full_like(action, self.WAIT))
        loc, stock = self.cur_state()
        v = self.cur
        t = self.t
        is_wait = action == self.WAIT
        is_depot = action == 0
        is_cust = ~is_wait & ~is_depot
        dest = torch.where(is_wait, loc, action)

        d = self.dist[ar, loc, dest]
        # realised travel time (float64 for exact agreement with the reference)
        t64 = t.double()
        rush_exp = rush(t64, self.T)
        sigma = self.severity * (self.sig[ar, loc, dest] + self.T["sigma_rush"] * (rush_exp - 1.0) / self.T["rush_amp"])
        bucket = torch.clamp(torch.floor(t64 / self.H * self.T["buckets"]), 0, self.T["buckets"] - 1).long()
        zz = hash_normal(self.seed, loc, dest, bucket)
        tt = d.double() * rush(t64, self.T, self.severity) * torch.exp(sigma * zz - 0.5 * sigma ** 2)
        arrive = t64 + tt
        ett = d * rush(t, self.T)  # expected travel time (public)

        e_dest, l_dest = self.e[ar, dest].double(), self.l[ar, dest].double()
        s_dest, dem_dest = self.s[ar, dest].double(), self.dem[ar, dest]
        late = is_cust & (arrive > l_dest)
        ok = is_cust & ~late
        start = torch.maximum(arrive, e_dest)

        # next time the van is free (actual and expected)
        hidden_r = torch.where(self.r > t[:, None], self.r, torch.full_like(self.r, float("inf")))
        next_rel = hidden_r.min(1).values.double()
        wait_until = torch.minimum(t64 + self.E["wait_time"], torch.maximum(next_rel, t64 + 1e-6))
        free = torch.where(is_wait, wait_until,
               torch.where(is_depot, arrive + self.E["reload_time"],
               torch.where(late, arrive, start + s_dest)))
        e_exp = torch.maximum(t + ett, self.e[ar, dest])
        free_exp = torch.where(is_wait, wait_until.to(dt),
                   torch.where(is_depot, t + ett + self.E["reload_time"],
                   torch.where(is_cust, e_exp + self.s[ar, dest], t)))

        # apply to the deciding van (masked writes, no host sync)
        m = active

        def upd(x, val):
            x[ar, v] = torch.where(m, val.to(x.dtype), x[ar, v])

        upd(self.van_free, free)
        upd(self.van_free_exp, free_exp)
        upd(self.van_loc, torch.where(is_wait, loc, dest))
        new_stock = torch.where(is_depot, torch.full_like(stock, self.Q), torch.where(ok, stock - dem_dest, stock))
        upd(self.van_stock, new_stock)
        busy = torch.where(is_wait, torch.zeros_like(tt), tt + torch.where(ok, s_dest, torch.zeros_like(tt))
                           + torch.where(is_depot, torch.full_like(tt, self.E["reload_time"]), torch.zeros_like(tt)))
        upd(self.van_busy, self.van_busy[ar, v] + busy.to(dt))
        upd(self.van_served, self.van_served[ar, v] + ok.to(dt))

        cm = m & is_cust

        def upc(x, val):
            x[ar, dest] = torch.where(cm, val.to(x.dtype), x[ar, dest])

        upc(self.assigned, torch.ones_like(cm))
        upc(self.served, ok)
        upc(self.lost, late)
        upc(self.done_time, arrive)
        upc(self.deliver_time, start - self.r[ar, dest].double())

        dist_step = torch.where(is_wait, torch.zeros_like(d), d) * m.to(dt)
        self.dist_total += dist_step
        reward = -self.E["dist_cost"] * dist_step - self.E["lost_penalty"] * (late & m).to(dt)
        self.steps += m.long()

        if self.record:
            self.traj.append({k: x.detach().cpu().clone() for k, x in dict(
                active=m, van=v, src=loc, dst=dest, action=action, t=t64, arrive=arrive, free=free,
                late=late, ok=ok).items()})

        # ---- advance to the next decision
        nxt = torch.argmin(self.van_free, 1)
        t_new = self.van_free[ar, nxt]
        t_new_dt = t_new.to(dt)
        self.t = torch.where(m, t_new_dt, self.t)
        self.cur = torch.where(m, nxt, self.cur)
        # orders whose deadline passed before anyone took them are lost
        expire = m[:, None] & self.visible() & ~self.assigned & (self.l < self.t[:, None])
        closing = m & (t_new >= self.H)
        expire = expire | (closing[:, None] & ~self.assigned)
        self.assigned |= expire
        self.lost |= expire
        self.done_time = torch.where(expire, self.t[:, None], self.done_time)
        reward = reward - self.E["lost_penalty"] * expire.sum(1).to(dt)

        finished = m & (self.assigned.all(1) | closing)
        # vans drive back to the kitchen at the end of the day
        back = self.dist[ar[:, None], self.van_loc, torch.zeros_like(self.van_loc)].sum(1) * finished.to(dt)
        self.dist_total += back
        reward = reward - self.E["dist_cost"] * back
        self.ret += reward * m.to(dt)
        self.done = self.done | finished
        if finished.any():
            self._collect(finished)
            if self.auto_reset:
                self._load(finished)
        return reward, finished

    def _collect(self, finished):
        N, V, H = self.N, self.V, self.H
        f = finished
        served = self.served[f].sum(1).float()
        lost = self.lost[f].sum(1).float()
        info = {
            "inst": self.inst[f].cpu(),
            "return": self.ret[f].float().cpu(),
            "served": served.cpu(),
            "lost": lost.cpu(),
            "served_pct": (100 * served / N).cpu(),
            "distance": self.dist_total[f].float().cpu(),
            "delivery_time": ((self.deliver_time[f] * self.served[f]).sum(1) / served.clamp(min=1)).float().cpu(),
            "vans_used": (self.van_served[f] > 0).sum(1).float().cpu(),
            "van_busy_pct": (100 * self.van_busy[f].sum(1) / (V * H)).float().cpu(),
            "decisions": self.steps[f].float().cpu(),
        }
        self.finished_info.append(info)

    def pop_finished(self):
        if not self.finished_info:
            return None
        out = {k: torch.cat([x[k] for x in self.finished_info]) for k in self.finished_info[0]}
        self.finished_info = []
        return out

    # ---------------------------------------------------------- observation
    def observe(self):
        """Return dict of tensors for the policy (no hidden information)."""
        B, n, H, Q = self.B, self.n, self.H, self.Q
        dt = self.dtype
        t = self.t
        loc, stock = self.cur_state()
        vis = self.visible()
        hidden = ~vis
        is_depot = torch.zeros(B, n, dtype=torch.bool, device=self.device)
        is_depot[:, 0] = True
        known_done = self.assigned & (self.done_time <= t[:, None]) & ~is_depot
        served_o = known_done & self.served
        lost_o = known_done & self.lost
        assigned_o = self.assigned & ~known_done & ~is_depot
        open_o = vis & ~self.assigned
        ett = self.expected_tt_from(loc)
        mask = self.action_mask()
        # where other vans are heading and when they are expected to be free
        others = torch.ones(B, self.V, dtype=torch.bool, device=self.device)
        others[self.ar, self.cur] = False
        heading = torch.zeros(B, n, device=self.device, dtype=dt)
        heading.scatter_add_(1, self.van_loc, others.to(dt))
        eta = torch.full((B, n), 0.0, device=self.device, dtype=dt)
        rel_free = ((self.van_free_exp - t[:, None]).clamp(min=0) / H) * others.to(dt)
        eta.scatter_add_(1, self.van_loc, rel_free)
        f = torch.stack([
            self.coords[..., 0] / 100, self.coords[..., 1] / 100, self.dem / Q,
            (self.e - t[:, None]) / H, (self.l - t[:, None]) / H, is_depot.to(dt), open_o.to(dt),
            assigned_o.to(dt), served_o.to(dt), lost_o.to(dt), hidden.to(dt), ett / 100,
            (self.l - t[:, None] - ett) / H, (self.dem <= stock[:, None]).to(dt), mask[:, :n].to(dt),
            heading / self.V, eta,
        ], -1)
        f = torch.where(hidden[..., None], torch.zeros_like(f), f)
        f[..., NODE_FEATURES.index("hidden")] = hidden.to(dt)
        exists = ~hidden
        N = self.N
        others_f = others.to(dt)
        g = torch.stack([
            t / H, stock / Q, hidden[:, 1:].sum(1).to(dt) / N, open_o.sum(1).to(dt) / N,
            served_o.sum(1).to(dt) / N, lost_o.sum(1).to(dt) / N, (loc == 0).to(dt),
            (rel_free.sum(1) / others_f.sum(1).clamp(min=1)), (self.van_stock * others_f).sum(1) / (Q * others_f.sum(1).clamp(min=1)),
        ], -1)
        # edge features: expected travel time at time t, distance, uncertainty
        rush_t = rush(t, self.T)[:, None, None]
        ef = [self.dist * rush_t / 100, self.dist / 100]
        if self.unc is not None:
            bucket = torch.clamp(torch.floor(t / H * self.unc.shape[1]), 0, self.unc.shape[1] - 1).long()
            u = self.unc[self.ar, bucket]  # (B, n, n, 2)
            ef += [u[..., 0], u[..., 1]]
        else:
            zero = torch.zeros_like(self.dist)
            ef += [zero, zero]
        edge = torch.stack(ef, -1)
        pair = exists[:, :, None] & exists[:, None, :]
        edge = torch.where(pair[..., None], edge, torch.zeros_like(edge))
        return {"node": f, "glob": g, "edge": edge, "mask": mask, "exists": exists, "loc": loc}

    def public_state(self, b):
        """Public information about env b for CPU baselines (numpy)."""
        vis = self.visible()[b]
        return {
            "t": float(self.t[b]), "cur": int(self.cur[b]), "coords": self.coords[b].cpu().numpy(),
            "demand": self.dem[b].cpu().numpy(), "tw_start": self.e[b].cpu().numpy(),
            "tw_end": self.l[b].cpu().numpy(), "service": self.s[b].cpu().numpy(),
            "open": (vis & ~self.assigned[b]).cpu().numpy(), "visible": vis.cpu().numpy(),
            "van_loc": self.van_loc[b].cpu().numpy(), "van_free_exp": self.van_free_exp[b].cpu().numpy(),
            "van_stock": self.van_stock[b].cpu().numpy(),
        }
