"""Dataset checks."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data as D  # noqa: E402
from src.config import load_config  # noqa: E402

CFG = load_config()


def test_all_checks_pass():
    data = D.generate(600, CFG, seed=1)
    for name, (ok, detail) in D.check_dataset(data, CFG).items():
        assert ok, f"{name}: {detail}"


def test_more_orders_checks_pass():
    data = D.generate(60, CFG, seed=2, num_customers=30)
    for name, (ok, detail) in D.check_dataset(data, CFG).items():
        assert ok, f"{name}: {detail}"


def test_generation_is_deterministic():
    a, b = D.generate(20, CFG, seed=5), D.generate(20, CFG, seed=5)
    for k in a:
        assert np.array_equal(a[k], b[k])


def test_different_seeds_give_disjoint_sets():
    a, b = D.generate(200, CFG, seed=5), D.generate(200, CFG, seed=6)
    assert not (D.instance_hashes(a) & D.instance_hashes(b))


def test_half_of_orders_known_at_start():
    data = D.generate(90, CFG, seed=3)
    known = (data["release"][:, 1:] == 0).sum(1)
    assert (known == CFG["problem"]["num_customers"] // 2).all()


def test_solomon_text_roundtrip(tmp_path):
    data = D.generate(3, CFG, seed=4)
    p = tmp_path / "x.txt"
    D.write_solomon(data, 0, str(p), 3, 30)
    inst, vans, cap = D.read_solomon(str(p))
    assert vans == 3 and cap == 30
    assert np.array_equal(inst["coords"], data["coords"][0])
    assert np.array_equal(inst["release"], data["release"][0])


def test_traffic_noise_is_standard_normal():
    z = D.hash_normal_np(np.arange(20000), 3, 7, 2)
    assert abs(z.mean()) < 0.03 and abs(z.std() - 1) < 0.03
