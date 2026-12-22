"""Slow, readable reference simulator for ONE instance (plain Python + numpy).

It implements the same rules as env.py, one van and one customer at a time.
tests/test_env.py checks that both simulators give the same rewards, masks
and final results. The OR-Tools baseline also runs on this simulator because
it needs no torch.
"""
import math

import numpy as np

from . import data as D


class ReferenceEnv:
    def __init__(self, data, i, cfg, severity=1.0, record=False):
        P, self.T, self.E = cfg["problem"], cfg["traffic"], cfg["env"]
        self.Q, self.H, self.V = float(P["van_capacity"]), float(P["horizon"]), P["num_vans"]
        self.severity = severity
        self.coords = data["coords"][i].astype(np.float64)
        self.dem = data["demand"][i].astype(np.float64)
        self.e = data["tw_start"][i].astype(np.float64)
        self.l = data["tw_end"][i].astype(np.float64)
        self.s = data["service"][i].astype(np.float64)
        self.r = data["release"][i].astype(np.float64)
        self.seed = int(data["traffic_seed"][i])
        self.n = len(self.dem)
        self.N = self.n - 1
        self.WAIT = self.n
        self.dist = D.distance_matrix_np(self.coords)
        self.sig = D.static_sigma_np(self.coords, self.T)
        self.t = 0.0
        self.van_loc = [0] * self.V
        self.van_free = [0.0] * self.V
        self.van_free_exp = [0.0] * self.V
        self.van_stock = [self.Q] * self.V
        self.van_busy = [0.0] * self.V
        self.van_served = [0] * self.V
        self.cur = 0
        self.assigned = [False] * self.n
        self.assigned[0] = True
        self.served = [False] * self.n
        self.lost = [False] * self.n
        self.done_time = [0.0] * self.n
        self.deliver_time = [0.0] * self.n
        self.dist_total = 0.0
        self.ret = 0.0
        self.steps = 0
        self.done = False
        self.record = record
        self.traj = []

    def rush(self, t, severity=1.0):
        return float(D.rush_np(t, self.T, severity))

    def visible(self, j):
        return self.r[j] <= self.t

    def action_mask(self):
        v = self.cur
        loc, stock = self.van_loc[v], self.van_stock[v]
        mask = [False] * (self.n + 1)
        for j in range(1, self.n):
            if not self.visible(j) or self.assigned[j] or self.dem[j] > stock:
                continue
            if self.t + self.dist[loc, j] * self.rush(self.t) <= self.l[j]:
                mask[j] = True
        mask[0] = not (loc == 0 and stock >= self.Q)
        mask[self.WAIT] = True
        return mask

    def step(self, a):
        assert not self.done
        v, t = self.cur, self.t
        loc, stock = self.van_loc[v], self.van_stock[v]
        reward = 0.0
        if a == self.WAIT:
            next_rel = min([self.r[j] for j in range(1, self.n) if self.r[j] > t], default=math.inf)
            until = min(t + self.E["wait_time"], max(next_rel, t + 1e-6))
            self.van_free[v] = until
            self.van_free_exp[v] = until
            if self.record:
                self.traj.append(dict(van=v, src=loc, dst=loc, action=a, t=t, arrive=t, free=until, late=False, ok=False))
        else:
            j = a
            d = self.dist[loc, j]
            sigma = self.severity * (self.sig[loc, j] + self.T["sigma_rush"] * (self.rush(t) - 1.0) / self.T["rush_amp"])
            b = int(D.time_bucket_np(t, self.T, self.H))
            z = float(D.hash_normal_np(self.seed, loc, j, b))
            tt = d * self.rush(t, self.severity) * math.exp(sigma * z - 0.5 * sigma ** 2)
            arrive = t + tt
            ett = d * self.rush(t)
            self.dist_total += d
            reward -= self.E["dist_cost"] * d
            late = ok = False
            if j == 0:
                free = arrive + self.E["reload_time"]
                free_exp = t + ett + self.E["reload_time"]
                self.van_stock[v] = self.Q
                busy = tt + self.E["reload_time"]
            else:
                self.assigned[j] = True
                self.done_time[j] = arrive
                if arrive > self.l[j]:
                    late = True
                    self.lost[j] = True
                    free = arrive
                    busy = tt
                    reward -= self.E["lost_penalty"]
                else:
                    ok = True
                    start = max(arrive, self.e[j])
                    self.served[j] = True
                    self.deliver_time[j] = start - self.r[j]
                    free = start + self.s[j]
                    busy = tt + self.s[j]
                    self.van_stock[v] = stock - self.dem[j]
                    self.van_served[v] += 1
                free_exp = max(t + ett, self.e[j]) + self.s[j]
            self.van_free[v] = free
            self.van_free_exp[v] = free_exp
            self.van_loc[v] = j
            self.van_busy[v] += busy
            if self.record:
                self.traj.append(dict(van=v, src=loc, dst=j, action=a, t=t, arrive=arrive, free=free, late=late, ok=ok))
        self.steps += 1

        # next decision: the van that is free first (lowest index on ties)
        nxt = min(range(self.V), key=lambda k: (self.van_free[k], k))
        self.cur = nxt
        self.t = self.van_free[nxt]
        closing = self.t >= self.H
        for j in range(1, self.n):
            if self.assigned[j]:
                continue
            if (self.visible(j) and self.l[j] < self.t) or closing:
                self.assigned[j] = True
                self.lost[j] = True
                self.done_time[j] = self.t
                reward -= self.E["lost_penalty"]
        if all(self.assigned) or closing:
            back = sum(self.dist[self.van_loc[k], 0] for k in range(self.V))
            self.dist_total += back
            reward -= self.E["dist_cost"] * back
            self.done = True
        self.ret += reward
        return reward, self.done

    def metrics(self):
        served = sum(self.served)
        return {
            "return": self.ret, "served": served, "lost": sum(self.lost), "served_pct": 100 * served / self.N,
            "distance": self.dist_total,
            "delivery_time": sum(self.deliver_time[j] for j in range(self.n) if self.served[j]) / max(served, 1),
            "vans_used": sum(1 for k in range(self.V) if self.van_served[k] > 0),
            "van_busy_pct": 100 * sum(self.van_busy) / (self.V * self.H), "decisions": self.steps,
        }

    def public_state(self):
        vis = np.array([self.visible(j) for j in range(self.n)])
        return {
            "t": self.t, "cur": self.cur, "coords": self.coords, "demand": self.dem, "tw_start": self.e,
            "tw_end": self.l, "service": self.s, "open": vis & ~np.array(self.assigned), "visible": vis,
            "van_loc": np.array(self.van_loc), "van_free_exp": np.array(self.van_free_exp),
            "van_stock": np.array(self.van_stock),
        }
