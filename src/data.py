"""Synthetic Solomon-style instances, the traffic model, dataset checks and I/O.

This module only uses numpy, so the slow reference simulator and the OR-Tools
workers can import it without torch.

An instance has node 0 = kitchen (depot) and nodes 1..N = customers. Arrays:
  coords (n, 2) int     demand (n,) int      release (n,) int (0 = known at start)
  tw_start (n,) int     tw_end (n,) int      service (n,) int
  cls () int  (0 = random R, 1 = clustered C, 2 = mixed RC)
  traffic_seed () int64 (drives the random delays; never shown to a policy)
"""
import hashlib
import os

import numpy as np

CLASS_NAMES = ["random", "clustered", "mixed"]
FIELDS = ["coords", "demand", "release", "tw_start", "tw_end", "service", "cls", "traffic_seed"]
M32 = 0xFFFFFFFF


# ----------------------------------------------------------------------------
# Traffic model (numpy). env.py has the same formulas in torch.
# ----------------------------------------------------------------------------
def rush_np(t, tcfg, severity=1.0):
    """Expected slow-down factor at departure time t (1 = free flow)."""
    t = np.asarray(t, dtype=np.float64)
    bump = 0.0
    for p in tcfg["rush_peaks"]:
        bump = bump + np.exp(-0.5 * ((t - p) / tcfg["rush_width"]) ** 2)
    return 1.0 + severity * tcfg["rush_amp"] * bump


def rush_max(tcfg, horizon):
    return float(rush_np(np.linspace(0, horizon, 4001), tcfg).max())


def risk_np(x, y, tcfg):
    """Risk level in [0, 1] of a point (max over the fixed risky zones)."""
    r = 0.0
    for zx, zy, zr in tcfg["risk_zones"]:
        r = np.maximum(r, np.exp(-0.5 * ((x - zx) ** 2 + (y - zy) ** 2) / zr ** 2))
    return r


def static_sigma_np(coords, tcfg):
    """Per-road noise level from the risk at the road's midpoint. coords (..., n, 2)."""
    c = np.asarray(coords, dtype=np.float64)
    mx = 0.5 * (c[..., :, None, 0] + c[..., None, :, 0])
    my = 0.5 * (c[..., :, None, 1] + c[..., None, :, 1])
    return tcfg["sigma_base"] + tcfg["sigma_risk"] * risk_np(mx, my, tcfg)


def distance_matrix_np(coords):
    c = np.asarray(coords, dtype=np.float64)
    diff = c[..., :, None, :] - c[..., None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


def _mix_np(x):
    x = np.asarray(x, dtype=np.int64)
    x = (((x >> 16) ^ x) * 0x45D9F3B) & M32
    x = (((x >> 16) ^ x) * 0x45D9F3B) & M32
    return ((x >> 16) ^ x) & M32


def hash_normal_np(seed, i, j, b):
    """Deterministic N(0,1) draw for road (i, j) in time bucket b of one instance."""
    h = _mix_np(np.asarray(seed, dtype=np.int64) & M32)
    h = _mix_np(h ^ np.asarray(i, dtype=np.int64))
    h = _mix_np(h ^ (np.asarray(j, dtype=np.int64) + 1024))
    h = _mix_np(h ^ (np.asarray(b, dtype=np.int64) + 65536))
    u1 = (_mix_np(h ^ 0x9E3779B9).astype(np.float64) + 0.5) / 4294967296.0
    u2 = (_mix_np(h ^ 0x7F4A7C15).astype(np.float64) + 0.5) / 4294967296.0
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def time_bucket_np(t, tcfg, horizon):
    k = tcfg["buckets"]
    return np.clip(np.floor(np.asarray(t, dtype=np.float64) / horizon * k), 0, k - 1).astype(np.int64)


def expected_tt_np(dist, t, tcfg):
    """Expected travel time: what every method is allowed to know."""
    return dist * rush_np(t, tcfg)


def actual_tt_np(dist, sig_static, t, seed, i, j, tcfg, horizon, severity=1.0):
    """Realised travel time (hidden from all methods until the van arrives)."""
    rush_exp = rush_np(t, tcfg)
    sigma = severity * (sig_static + tcfg["sigma_rush"] * (rush_exp - 1.0) / tcfg["rush_amp"])
    z = hash_normal_np(seed, i, j, time_bucket_np(t, tcfg, horizon))
    return dist * rush_np(t, tcfg, severity) * np.exp(sigma * z - 0.5 * sigma ** 2)


# ----------------------------------------------------------------------------
# Instance generation
# ----------------------------------------------------------------------------
def generate(num, cfg, seed, num_customers=None):
    """Generate `num` instances, equal shares of random / clustered / mixed."""
    P, T = cfg["problem"], cfg["traffic"]
    N = int(num_customers or P["num_customers"])
    n, H, s = N + 1, P["horizon"], P["service_time"]
    rng = np.random.default_rng(seed)

    cls = np.arange(num) % 3
    rng.shuffle(cls)

    # --- coordinates (Solomon style: integers in [0, 100]) ---
    rand_xy = rng.uniform(0, P["grid"], (num, N, 2))
    kmin, kmax = P["num_clusters"]
    k = rng.integers(kmin, kmax + 1, num)
    centers = rng.uniform(15, P["grid"] - 15, (num, kmax, 2))
    which = (rng.random((num, N)) * k[:, None]).astype(np.int64)
    clus_xy = centers[np.arange(num)[:, None], which] + rng.normal(0, P["cluster_std"], (num, N, 2))
    clustered = (cls == 1)[:, None] | ((cls == 2)[:, None] & (np.arange(N)[None] < N // 2))
    xy = np.where(clustered[..., None], clus_xy, rand_xy)
    xy = np.clip(np.rint(xy), 0, P["grid"])
    depot = np.array(P["depot"], dtype=np.float64)
    on_depot = (xy == depot).all(-1)
    xy[on_depot, 0] += 1  # no customer exactly at the kitchen
    coords = np.concatenate([np.broadcast_to(depot, (num, 1, 2)), xy], 1)

    demand = np.zeros((num, n), np.int64)
    demand[:, 1:] = rng.integers(P["demand_min"], P["demand_max"] + 1, (num, N))

    # --- which orders are known at the start ---
    n_dyn = int(round(N * P["dynamic_fraction"]))
    rank = np.argsort(rng.random((num, N)), 1).argsort(1)
    dynamic = rank < n_dyn

    # --- release times and windows that are reachable in time ---
    d0 = np.sqrt(((coords[:, 1:] - depot) ** 2).sum(-1))
    rmax_factor = rush_max(T, H)
    latest_end = np.floor(H - s - d0 * rmax_factor)               # still back before closing
    r_hi = np.minimum(P["order_cutoff"], latest_end - np.ceil(d0 * rmax_factor) - P["tw_margin"])
    r_hi = np.maximum(r_hi, 1)
    release = np.where(dynamic, 1 + np.floor(rng.random((num, N)) * r_hi), 0)

    width = rng.integers(P["tw_width_min"], P["tw_width_max"] + 1, (num, N)).astype(np.float64)
    arrive = release + d0 * rush_np(release, T)                     # earliest expected arrival
    e_hi = np.maximum(release, latest_end - width)
    tw_start = np.floor(release + rng.random((num, N)) * (e_hi - release + 1))
    tw_end = np.minimum(tw_start + width, latest_end)
    need = np.ceil(arrive) + P["tw_margin"]
    tw_end = np.maximum(tw_end, need)
    tw_start = np.minimum(tw_start, tw_end - P["tw_margin"])
    tw_start = np.maximum(tw_start, release)

    def with_depot(x, depot_value):
        out = np.full((num, n), depot_value, np.int64)
        out[:, 1:] = x
        return out

    data = {
        "coords": coords.astype(np.int16),
        "demand": demand.astype(np.int16),
        "release": with_depot(release, 0).astype(np.int16),
        "tw_start": with_depot(tw_start, 0).astype(np.int16),
        "tw_end": with_depot(tw_end, H).astype(np.int16),
        "service": with_depot(np.full((num, N), s), 0).astype(np.int16),
        "cls": cls.astype(np.int8),
        # unique within a split and disjoint across splits (split seeds differ)
        "traffic_seed": (int(seed) * 1_000_000 + rng.permutation(num)).astype(np.int64),
    }
    return data


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------
def check_dataset(data, cfg):
    """Return a dict of named checks -> (passed, detail). Raises nothing."""
    P, T = cfg["problem"], cfg["traffic"]
    H, Q = P["horizon"], P["van_capacity"]
    num, n = data["demand"].shape
    N = n - 1
    c = data["coords"].astype(np.float64)
    r = data["release"][:, 1:].astype(np.float64)
    e = data["tw_start"][:, 1:].astype(np.float64)
    l = data["tw_end"][:, 1:].astype(np.float64)
    s = data["service"][:, 1:].astype(np.float64)
    dem = data["demand"][:, 1:]
    d0 = np.sqrt(((c[:, 1:] - c[:, :1]) ** 2).sum(-1))
    out = {}

    def add(name, ok, detail=""):
        out[name] = (bool(ok), detail)

    counts = np.bincount(data["cls"], minlength=3)
    add("equal class shares", counts.max() - counts.min() <= 1, dict(zip(CLASS_NAMES, counts.tolist())))
    add("coords inside grid", (c >= 0).all() and (c <= P["grid"]).all())
    add("depot is node 0, no demand", (data["demand"][:, 0] == 0).all() and (c[:, 0] == P["depot"]).all())
    add("demand in range", (dem >= P["demand_min"]).all() and (dem <= P["demand_max"]).all())
    add("any single order fits in a van", dem.max() <= Q, f"max demand {dem.max()} <= capacity {Q}")
    known = (r == 0).sum(1)
    exp_known = N - int(round(N * P["dynamic_fraction"]))
    add("known-at-start share", (known >= exp_known).all(),
        f"{exp_known}/{N} known; mean known {known.mean():.2f}")
    add("new orders stop before cutoff", (r <= P["order_cutoff"]).all(), f"max release {r.max():.0f}")
    add("window starts after order appears", (e >= r).all())
    add("windows are non-empty", (l > e).all(), f"min width {(l - e).min():.0f}")
    arrive = r + d0 * rush_np(r, T)
    slack = l - arrive
    add("every order reachable in time after it appears", (slack >= 0).all(),
        f"min slack from kitchen at release: {slack.min():.1f} min")
    back = l + s + d0 * rush_max(T, H)
    add("van can return before closing", (back <= H + 1e-6).all(), f"latest return {back.max():.1f} <= {H}")
    seeds = data["traffic_seed"]
    add("traffic seeds unique", len(np.unique(seeds)) == num)
    return out


def instance_hashes(data):
    keys = ["coords", "demand", "release", "tw_start", "tw_end"]
    num = data["demand"].shape[0]
    rows = np.concatenate([data[k].reshape(num, -1).astype(np.int64) for k in keys], 1)
    return {hashlib.md5(row.tobytes()).hexdigest() for row in rows}


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------
def save_split(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **data)


def load_split(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def subset(data, idx):
    return {k: v[idx] for k, v in data.items()}


def to_solomon_txt(data, i, name):
    """Write one instance in Solomon's text layout plus a RELEASE column."""
    n = data["demand"].shape[1]
    lines = [name, "", "VEHICLE", "NUMBER     CAPACITY", "", "CUSTOMER",
             "CUST NO.  XCOORD.   YCOORD.    DEMAND   READY TIME  DUE DATE   SERVICE TIME   RELEASE TIME", ""]
    for j in range(n):
        x, y = data["coords"][i, j]
        lines.append(f"{j:5d} {x:9d} {y:10d} {data['demand'][i, j]:10d} {data['tw_start'][i, j]:12d}"
                     f" {data['tw_end'][i, j]:10d} {data['service'][i, j]:10d} {data['release'][i, j]:14d}")
    return lines


def write_solomon(data, i, path, vans, capacity):
    lines = to_solomon_txt(data, i, os.path.splitext(os.path.basename(path))[0])
    lines[4] = f"{vans:5d} {capacity:12d}"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def read_solomon(path):
    """Read a Solomon file (with or without the RELEASE column)."""
    with open(path) as f:
        rows = [ln.split() for ln in f if ln.strip()]
    vans, cap = None, None
    table = []
    for k, row in enumerate(rows):
        if row[0].upper() == "NUMBER":
            vans, cap = int(rows[k + 1][0]), int(rows[k + 1][1])
        if row[0].isdigit() and len(row) >= 7:
            table.append([float(v) for v in row])
    t = np.array(table)
    out = {"coords": t[:, 1:3], "demand": t[:, 3], "tw_start": t[:, 4], "tw_end": t[:, 5], "service": t[:, 6],
           "release": t[:, 7] if t.shape[1] > 7 else np.zeros(len(t))}
    return out, vans, cap
