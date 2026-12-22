"""Baselines that use the same public information as the learned policies.

* Nearest Neighbor (batched torch, runs on the vectorised env)
* OR-Tools VRPTW with refills, re-planned whenever new orders appear
  (runs on the reference simulator in parallel CPU processes)
"""
import multiprocessing as mp
import os
import time

import numpy as np

from . import data as D


# ----------------------------------------------------------------------------
# generic rollout on the vectorised env
# ----------------------------------------------------------------------------
def rollout(env, act_fn, max_steps=10000):
    """Run until every env in the batch is done. act_fn(env, obs) -> actions (B,)."""
    import torch
    t0 = time.perf_counter()
    decisions = 0
    for _ in range(max_steps):
        if bool(env.done.all()):
            break
        obs = env.observe()
        with torch.no_grad():
            a = act_fn(env, obs)
        decisions += int((~env.done).sum())
        env.step(a)
    if env.device.type == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    info = env.pop_finished()
    info["ms_per_decision"] = 1000 * wall / max(decisions, 1)
    return info


# ----------------------------------------------------------------------------
# Nearest Neighbor
# ----------------------------------------------------------------------------
def nearest_neighbor_act(env, obs):
    """Go to the closest (expected travel time) feasible customer; if none,
    refill when not full, else wait."""
    import torch
    mask = obs["mask"]
    loc, stock = env.cur_state()
    ett = env.expected_tt_from(loc)
    cust_mask = mask[:, 1:env.n]
    score = torch.where(cust_mask, ett[:, 1:], torch.full_like(ett[:, 1:], float("inf")))
    best = score.argmin(1) + 1
    has = cust_mask.any(1)
    refill = mask[:, 0] & (stock < env.Q) & (loc != 0)
    wait = torch.full_like(best, env.WAIT)
    return torch.where(has, best, torch.where(refill, torch.zeros_like(best), wait))


# ----------------------------------------------------------------------------
# OR-Tools re-planning
# ----------------------------------------------------------------------------
class ORToolsPlanner:
    def __init__(self, cfg, time_limit=0.5, scale=10):
        self.cfg = cfg
        self.P, self.T, self.E = cfg["problem"], cfg["traffic"], cfg["env"]
        self.time_limit = time_limit
        self.scale = scale
        self.plan = None
        self.known = set()
        self.solve_time = 0.0
        self.solves = 0

    def reset(self):
        self.plan = None
        self.known = set()

    def act(self, ps, mask):
        n = len(ps["demand"])
        visible = set(np.flatnonzero(ps["visible"][1:]) + 1)
        if self.plan is None or (visible - self.known):
            self._replan(ps)
            self.known = visible
        v = ps["cur"]
        for attempt in range(2):
            while self.plan[v]:
                nxt = self.plan[v].pop(0)
                if mask[nxt]:
                    return nxt
            if attempt == 0 and any(mask[1:n]):
                self._replan(ps)  # plan ran out but something is still feasible
            else:
                break
        return n  # wait

    def _replan(self, ps):
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
        t0 = time.perf_counter()
        sc = self.scale
        V, Q, H = self.P["num_vans"], int(self.P["van_capacity"]), self.P["horizon"]
        t = ps["t"]
        cust = [int(j) for j in np.flatnonzero(ps["open"]) if j > 0]
        reload_per_van = 2
        n_reload = V * reload_per_van
        # node list: 0 depot(end) | customers | reload copies | van starts
        nodes = [0] + cust + [0] * n_reload + [int(x) for x in ps["van_loc"]]
        kind = ["end"] + ["cust"] * len(cust) + ["reload"] * n_reload + ["start"] * V
        m = len(nodes)
        xy = ps["coords"][nodes]
        dist = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        tt = dist * float(D.rush_np(t, self.T))
        service = np.array([ps["service"][nd] if k == "cust" else (self.E["reload_time"] if k == "reload" else 0)
                            for nd, k in zip(nodes, kind)])
        starts = list(range(m - V, m))
        manager = pywrapcp.RoutingIndexManager(m, V, starts, [0] * V)
        routing = pywrapcp.RoutingModel(manager)
        dist_i = np.rint(dist * sc).astype(np.int64)
        time_i = np.rint((tt + service[:, None]) * sc).astype(np.int64)

        def dist_cb(a, b):
            return int(dist_i[manager.IndexToNode(a), manager.IndexToNode(b)])

        def time_cb(a, b):
            return int(time_i[manager.IndexToNode(a), manager.IndexToNode(b)])

        dem = [0] + [int(ps["demand"][j]) for j in cust] + [-Q] * n_reload + [0] * V

        def dem_cb(a):
            return dem[manager.IndexToNode(a)]

        routing.SetArcCostEvaluatorOfAllVehicles(routing.RegisterTransitCallback(dist_cb))
        tcb = routing.RegisterTransitCallback(time_cb)
        horizon = int(2 * H * sc)
        routing.AddDimension(tcb, horizon, horizon, False, "time")
        tdim = routing.GetDimensionOrDie("time")
        for k, j in enumerate(cust):
            idx = manager.NodeToIndex(1 + k)
            tdim.CumulVar(idx).SetRange(int(np.ceil(max(ps["tw_start"][j], t) * sc)), int(np.floor(ps["tw_end"][j] * sc)))
        for v in range(V):
            st = int(np.rint(max(t, ps["van_free_exp"][v]) * sc))
            tdim.CumulVar(routing.Start(v)).SetRange(st, st)
        dcb = routing.RegisterUnaryTransitCallback(dem_cb)
        routing.AddDimension(dcb, Q, Q, False, "load")
        ldim = routing.GetDimensionOrDie("load")
        for v in range(V):
            used = int(round(Q - ps["van_stock"][v]))
            ldim.CumulVar(routing.Start(v)).SetRange(used, used)
        for node in range(m):
            if kind[node] in ("cust", "start"):
                ldim.SlackVar(manager.NodeToIndex(node)).SetValue(0)
        penalty = int(self.E["lost_penalty"] / self.E["dist_cost"] * sc)
        for k in range(len(cust)):
            routing.AddDisjunction([manager.NodeToIndex(1 + k)], penalty)
        for k in range(n_reload):
            routing.AddDisjunction([manager.NodeToIndex(1 + len(cust) + k)], 0)
        params = pywrapcp.DefaultRoutingSearchParameters()
        params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        params.time_limit.FromMilliseconds(int(self.time_limit * 1000))
        sol = routing.SolveWithParameters(params)
        plan = {v: [] for v in range(V)}
        if sol is not None:
            for v in range(V):
                idx = sol.Value(routing.NextVar(routing.Start(v)))
                while not routing.IsEnd(idx):
                    node = manager.IndexToNode(idx)
                    plan[v].append(nodes[node] if kind[node] == "cust" else 0)
                    idx = sol.Value(routing.NextVar(idx))
        self.plan = plan
        self.solve_time += time.perf_counter() - t0
        self.solves += 1


def _ortools_worker(args):
    data, indices, cfg, severity, time_limit = args
    from .env_reference import ReferenceEnv
    out = []
    for i in indices:
        env = ReferenceEnv(data, i, cfg, severity=severity)
        planner = ORToolsPlanner(cfg, time_limit=time_limit)
        t0 = time.perf_counter()
        while not env.done:
            mask = env.action_mask()
            a = planner.act(env.public_state(), mask)
            env.step(a)
        wall = time.perf_counter() - t0
        res = env.metrics()
        res["inst"] = int(i)
        res["ms_per_decision"] = 1000 * wall / max(env.steps, 1)
        res["solves"] = planner.solves
        out.append(res)
    return out


def run_ortools(data, cfg, severity=1.0, time_limit=0.5, workers=None, indices=None):
    """Solve many instances in parallel across CPU cores."""
    num = data["demand"].shape[0]
    indices = list(range(num)) if indices is None else list(indices)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    chunks = [indices[k::workers] for k in range(workers) if indices[k::workers]]
    ctx = mp.get_context("fork")
    with ctx.Pool(len(chunks)) as pool:
        parts = pool.map(_ortools_worker, [(data, c, cfg, severity, time_limit) for c in chunks])
    rows = sorted([r for p in parts for r in p], key=lambda r: r["inst"])
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def run_reference_policy(data, cfg, policy, severity=1.0, indices=None):
    """Run a python policy(env_ref, mask) -> action on the reference simulator."""
    from .env_reference import ReferenceEnv
    num = data["demand"].shape[0]
    rows = []
    for i in (range(num) if indices is None else indices):
        env = ReferenceEnv(data, i, cfg, severity=severity)
        while not env.done:
            env.step(policy(env, env.action_mask()))
        r = env.metrics()
        r["inst"] = i
        rows.append(r)
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}
