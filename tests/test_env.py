"""Simulator checks: the vectorised env must match the slow reference env."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data as D  # noqa: E402
from src.baselines import nearest_neighbor_act, rollout  # noqa: E402
from src.config import load_config  # noqa: E402
from src.env import DVRPEnv, NODE_FEATURES  # noqa: E402
from src.env_reference import ReferenceEnv  # noqa: E402

CFG = load_config()


def _random_valid(mask, gen):
    w = mask.double()
    # prefer customers so that many different situations are reached
    w[:, 1:-1] *= 4.0
    return torch.multinomial(w, 1, generator=gen).squeeze(1)


def _run_both(data, severity, seed, policy="random"):
    num = data["demand"].shape[0]
    env = DVRPEnv(data, CFG, device="cpu", dtype=torch.float64, severity=severity)
    gen = torch.Generator().manual_seed(seed)
    actions, rewards, masks = [[] for _ in range(num)], [[] for _ in range(num)], [[] for _ in range(num)]
    for _ in range(2000):
        if env.done.all():
            break
        obs = env.observe()
        a = _random_valid(obs["mask"], gen) if policy == "random" else nearest_neighbor_act(env, obs)
        active = (~env.done).clone()
        r, _ = env.step(a)
        for b in torch.nonzero(active).flatten().tolist():
            actions[b].append(int(a[b]))
            rewards[b].append(float(r[b]))
            masks[b].append(obs["mask"][b].tolist())
    assert env.done.all(), "episodes did not finish"
    info = env.pop_finished()
    order = torch.argsort(info["inst"])
    vec = {k: v[order].numpy() for k, v in info.items()}
    for b in range(num):
        ref = ReferenceEnv(data, b, CFG, severity=severity)
        for k, a in enumerate(actions[b]):
            assert ref.action_mask() == masks[b][k], f"mask differs env {b} step {k}"
            r, _ = ref.step(a)
            assert abs(r - rewards[b][k]) < 1e-9, f"reward differs env {b} step {k}: {r} vs {rewards[b][k]}"
        assert ref.done, f"reference not done for env {b}"
        m = ref.metrics()
        for key in ["return", "served", "lost", "distance", "delivery_time", "vans_used", "van_busy_pct", "decisions"]:
            # episode summaries are stored as float32
            assert abs(m[key] - vec[key][b]) < 1e-6 * max(1.0, abs(m[key])) + 1e-6, \
                f"{key} differs on env {b}: {m[key]} vs {vec[key][b]}"
    return vec


@pytest.mark.parametrize("severity,seed", [(1.0, 0), (1.5, 1)])
def test_vectorised_matches_reference_random_policy(severity, seed):
    data = D.generate(30, CFG, seed=100 + seed)
    vec = _run_both(data, severity, seed)
    assert vec["lost"].sum() > 0 and vec["served"].sum() > 0  # both outcomes were exercised


def test_vectorised_matches_reference_nearest_neighbor():
    data = D.generate(30, CFG, seed=7)
    _run_both(data, 1.0, 0, policy="nn")


def test_more_customers_matches_reference():
    data = D.generate(12, CFG, seed=9, num_customers=30)
    _run_both(data, 1.0, 3)


def test_always_a_valid_action_and_wait_allowed():
    data = D.generate(64, CFG, seed=11)
    env = DVRPEnv(data, CFG)
    gen = torch.Generator().manual_seed(0)
    while not env.done.all():
        obs = env.observe()
        assert obs["mask"].any(1).all()
        assert obs["mask"][:, -1].all()
        env.step(_random_valid(obs["mask"], gen))


def test_policy_never_sees_hidden_orders():
    data = D.generate(32, CFG, seed=12)
    env = DVRPEnv(data, CFG)
    gen = torch.Generator().manual_seed(0)
    hid = NODE_FEATURES.index("hidden")
    checked = 0
    while not env.done.all():
        obs = env.observe()
        hidden = env.r > env.t[:, None]
        f = obs["node"]
        other = torch.cat([f[..., :hid], f[..., hid + 1:]], -1)
        assert (other[hidden] == 0).all()
        assert (f[..., hid][hidden] == 1).all()
        assert (obs["edge"][hidden] == 0).all() and (obs["edge"].transpose(1, 2)[hidden] == 0).all()
        assert not obs["exists"][hidden].any()
        assert not obs["mask"][:, :-1][hidden].any()
        checked += int(hidden.sum())
        env.step(_random_valid(obs["mask"], gen))
    assert checked > 0


def test_outcome_hidden_until_arrival():
    """Served / lost flags only show once the van has actually arrived."""
    data = D.generate(32, CFG, seed=13)
    env = DVRPEnv(data, CFG)
    gen = torch.Generator().manual_seed(0)
    s_i, l_i = NODE_FEATURES.index("served"), NODE_FEATURES.index("lost")
    while not env.done.all():
        obs = env.observe()
        not_arrived = env.done_time > env.t[:, None]
        assert (obs["node"][..., s_i][not_arrived] == 0).all()
        assert (obs["node"][..., l_i][not_arrived] == 0).all()
        env.step(_random_valid(obs["mask"], gen))


def test_same_traffic_for_every_method():
    """Two different policies on the same instance face the same road delays."""
    data = D.generate(8, CFG, seed=14)
    a = ReferenceEnv(data, 0, CFG)
    b = ReferenceEnv(data, 0, CFG)
    j = int(np.flatnonzero(data["release"][0] == 0)[1])
    ra, _ = a.step(j)
    rb, _ = b.step(j)
    assert ra == rb and a.van_free == b.van_free


def test_nearest_neighbor_runs_batched():
    data = D.generate(40, CFG, seed=15)
    info = rollout(DVRPEnv(data, CFG), nearest_neighbor_act)
    assert len(info["served"]) == 40
    assert info["served_pct"].mean() > 50


def test_ortools_baseline_runs():
    from src.baselines import run_ortools
    data = D.generate(4, CFG, seed=16)
    res = run_ortools(data, CFG, time_limit=0.1, workers=2)
    assert len(res["served"]) == 4 and (res["solves"] >= 1).all()
