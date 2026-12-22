"""Load the YAML config and apply `key.sub=value` overrides from the command line."""
import copy
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = os.path.join(ROOT, "configs", "default.yaml")


def load_config(path=None, overrides=None):
    with open(path or DEFAULT) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def with_customers(cfg, n):
    cfg = copy.deepcopy(cfg)
    cfg["problem"]["num_customers"] = int(n)
    return cfg


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)
