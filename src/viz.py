"""Plots shared by the scripts and notebooks (matplotlib only)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import CLASS_NAMES  # noqa: E402


def draw_risk(ax, tcfg, grid=100):
    xs = np.linspace(0, grid, 120)
    X, Y = np.meshgrid(xs, xs)
    R = np.zeros_like(X)
    for zx, zy, zr in tcfg["risk_zones"]:
        R = np.maximum(R, np.exp(-0.5 * ((X - zx) ** 2 + (Y - zy) ** 2) / zr ** 2))
    ax.contourf(X, Y, R, levels=[0.3, 0.6, 1.01], colors=["#f6d6d0", "#eeb2a6"], alpha=0.7, zorder=0)


def plot_instance(ax, data, i, cfg, title=None):
    P = cfg["problem"]
    c = data["coords"][i].astype(float)
    r = data["release"][i].astype(float)
    dem = data["demand"][i]
    draw_risk(ax, cfg["traffic"], P["grid"])
    known = (r == 0)
    known[0] = False
    dyn = r > 0
    ax.scatter(c[known, 0], c[known, 1], s=18 + 6 * dem[known], c="#2b6cb0", label="known at start", zorder=3)
    sc = ax.scatter(c[dyn, 0], c[dyn, 1], s=18 + 6 * dem[dyn], c=r[dyn], cmap="autumn_r", vmin=0,
                    vmax=P["order_cutoff"], edgecolors="k", linewidths=0.5, label="appears later", zorder=3)
    ax.scatter([c[0, 0]], [c[0, 1]], marker="s", s=120, c="k", label="kitchen", zorder=4)
    ax.set_xlim(-3, P["grid"] + 3)
    ax.set_ylim(-3, P["grid"] + 3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title or f"{CLASS_NAMES[int(data['cls'][i])]} (instance {i})", fontsize=10)
    return sc


def plot_examples(data, cfg, rng_seed=0, path=None):
    rng = np.random.default_rng(rng_seed)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    sc = None
    for k, ax in enumerate(axes):
        idx = np.flatnonzero(data["cls"] == k)
        i = int(rng.choice(idx))
        sc = plot_instance(ax, data, i, cfg)
    axes[0].legend(loc="lower left", fontsize=7, framealpha=0.9)
    cb = fig.colorbar(sc, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("minute the order appears")
    fig.suptitle("Synthetic Solomon-style instances (dot size = meals; pink = risky roads)", fontsize=11)
    if path:
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------------
# Demo: record one day and animate it
# ----------------------------------------------------------------------------
VAN_COLORS = ["#1f77b4", "#9467bd", "#17becf", "#8c564b", "#e377c2"]


def record_day(data, i, cfg, act_fn, unc_fn=None, severity=1.0, device="cpu"):
    """Run one instance with a policy and keep everything needed to animate it."""
    import torch
    from .baselines import rollout
    from .data import subset
    from .env import DVRPEnv
    one = subset(data, np.array([i]))
    env = DVRPEnv(one, cfg, batch_size=1, device=device, severity=severity, unc_fn=unc_fn, record=True)
    info = rollout(env, act_fn)
    segs = []
    for s in env.traj:
        if bool(s["active"][0]):
            segs.append({k: (float(v[0]) if v.dtype.is_floating_point else int(v[0])) for k, v in s.items()})
    return {
        "coords": one["coords"][0].astype(float), "release": one["release"][0].astype(float),
        "demand": one["demand"][0], "tw_start": one["tw_start"][0], "tw_end": one["tw_end"][0],
        "served": env.served[0].cpu().numpy(), "lost": env.lost[0].cpu().numpy(),
        "done_time": env.done_time[0].cpu().numpy(), "segments": segs,
        "metrics": {k: float(v[0]) for k, v in info.items() if hasattr(v, "__len__")},
        "end": max([s["free"] for s in segs] + [0.0]), "vans": cfg["problem"]["num_vans"],
    }


def van_positions(rec, tau):
    pos, busy = [], []
    for v in range(rec["vans"]):
        segs = [s for s in rec["segments"] if s["van"] == v and s["t"] <= tau]
        if not segs:
            pos.append(rec["coords"][0])
            busy.append(False)
            continue
        s = segs[-1]
        a, b = rec["coords"][s["src"]], rec["coords"][s["dst"]]
        if tau < s["arrive"] and s["arrive"] > s["t"]:
            f = (tau - s["t"]) / (s["arrive"] - s["t"])
            pos.append(a + f * (b - a))
            busy.append(True)
        else:
            pos.append(b)
            busy.append(False)
    return np.array(pos), busy


def draw_day(ax, rec, tau, cfg, title):
    ax.clear()
    P = cfg["problem"]
    draw_risk(ax, cfg["traffic"], P["grid"])
    c, r = rec["coords"], rec["release"]
    n = len(c)
    done = rec["done_time"] <= tau
    for j in range(1, n):
        if r[j] > tau:
            continue
        x, y = c[j]
        if rec["served"][j] and done[j]:
            ax.scatter(x, y, s=70, c="#2f9e44", marker="o", zorder=3)
        elif rec["lost"][j] and done[j]:
            ax.scatter(x, y, s=80, c="#e03131", marker="X", zorder=3)
        else:
            new = tau - r[j] < 20 and r[j] > 0
            ax.scatter(x, y, s=150 if new else 60, facecolors="#ffd43b" if new else "white",
                       edgecolors="#f08c00", linewidths=2, zorder=3)
    # routes driven so far
    for s in rec["segments"]:
        if s["t"] > tau or s["src"] == s["dst"]:
            continue
        a, b = c[s["src"]], c[s["dst"]]
        f = 1.0 if tau >= s["arrive"] else (tau - s["t"]) / max(s["arrive"] - s["t"], 1e-6)
        e = a + f * (b - a)
        ax.plot([a[0], e[0]], [a[1], e[1]], color=VAN_COLORS[s["van"] % 5], lw=1.2, alpha=0.55, zorder=2)
    pos, _ = van_positions(rec, tau)
    for v, p in enumerate(pos):
        ax.scatter(p[0], p[1], s=140, marker="^", c=VAN_COLORS[v % 5], edgecolors="k", zorder=5)
    ax.scatter([c[0, 0]], [c[0, 1]], marker="s", s=140, c="k", zorder=4)
    served = int(sum(rec["served"][j] and done[j] for j in range(1, n)))
    lost = int(sum(rec["lost"][j] and done[j] for j in range(1, n)))
    shown = int((r[1:] <= tau).sum())
    clock = 8 * 60 + int(tau)
    ax.set_title(f"{title}\n{clock // 60:02d}:{clock % 60:02d}   orders so far {shown}   "
                 f"served {served}   lost {lost}", fontsize=10)
    ax.set_xlim(-3, P["grid"] + 3)
    ax.set_ylim(-3, P["grid"] + 3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def legend_handles():
    from matplotlib.lines import Line2D
    return [Line2D([], [], marker="s", ls="", c="k", label="kitchen"),
            Line2D([], [], marker="^", ls="", c=VAN_COLORS[0], mec="k", label="van"),
            Line2D([], [], marker="o", ls="", mfc="white", mec="#f08c00", label="waiting order"),
            Line2D([], [], marker="o", ls="", mfc="#ffd43b", mec="#f08c00", ms=10, label="new order"),
            Line2D([], [], marker="o", ls="", c="#2f9e44", label="served"),
            Line2D([], [], marker="X", ls="", c="#e03131", label="lost")]


def animate_days(recs, cfg, path=None, step=3.0, fps=10):
    """recs: list of (title, record). Side-by-side animation; saved as mp4 if path."""
    from matplotlib.animation import FuncAnimation
    end = max(rec["end"] for _, rec in recs) + step
    times = np.arange(0, end, step)
    fig, axes = plt.subplots(1, len(recs), figsize=(6.2 * len(recs), 6.6))
    axes = np.atleast_1d(axes)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=6, fontsize=9, frameon=False)

    def frame(k):
        for ax, (title, rec) in zip(axes, recs):
            draw_day(ax, rec, times[k], cfg, title)
        return []

    anim = FuncAnimation(fig, frame, frames=len(times), interval=1000 / fps)
    if path:
        from matplotlib.animation import writers
        try:  # ffmpeg shipped as a pip package, if installed
            import imageio_ffmpeg
            matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
        if path.endswith(".mp4") and not writers.is_available("ffmpeg"):
            path = path[:-4] + ".gif"  # no ffmpeg: save a GIF instead
        anim.save(path, writer="ffmpeg" if path.endswith(".mp4") else "pillow", fps=fps, dpi=90)
    return fig, anim, path


# ----------------------------------------------------------------------------
# Demo helpers used by the notebook and scripts/demo.py
# ----------------------------------------------------------------------------
POLICY_TITLES = {"mlp": "PPO + MLP", "gat": "PPO + GAT", "gat_unc": "PPO + GAT + uncertainty"}


def load_policy(kind, ckpt_path, cfg, unc_path):
    """Greedy policy from a saved checkpoint (CPU, offline)."""
    import torch
    from . import uncertainty as U
    from .models import build_model
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(kind, cfg).eval()
    model.load_state_dict(ck["model"])

    @torch.no_grad()
    def act(env, obs):
        logits, _ = model(obs)
        return logits.argmax(1)

    unc_fn = U.make_unc_fn(U.load(unc_path), cfg) if kind == "gat_unc" else None
    return act, unc_fn


def typical_instance(data, cfg, act, unc_fn, candidates=30, seed=0):
    """The instance whose model-vs-NN gap in served orders is closest to the
    average gap over random candidates (a typical day, not a cherry-picked one)."""
    from .baselines import nearest_neighbor_act
    rng = np.random.default_rng(seed)
    idx = rng.choice(data["demand"].shape[0], min(candidates, data["demand"].shape[0]), replace=False)
    gaps = np.array([record_day(data, int(i), cfg, act, unc_fn)["metrics"]["served"]
                     - record_day(data, int(i), cfg, nearest_neighbor_act)["metrics"]["served"] for i in idx])
    return int(idx[np.argmin(np.abs(gaps - gaps.mean()))]), float(gaps.mean())


def snapshots(recs, cfg, times, path=None):
    fig, axes = plt.subplots(len(recs), len(times), figsize=(4.2 * len(times), 5.0 * len(recs)))
    axes = np.atleast_2d(axes)
    for r, (title, rec) in enumerate(recs):
        for c, tau in enumerate(times):
            draw_day(axes[r, c], rec, tau, cfg, title)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=6, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    if path:
        fig.savefig(path, dpi=110)
    return fig


# ----------------------------------------------------------------------------
# Result plots used by results.ipynb
# ----------------------------------------------------------------------------
METHOD_ORDER = ["nn", "ortools", "mlp", "gat", "gat_unc"]
METHOD_COLORS = {"nn": "#adb5bd", "ortools": "#495057", "mlp": "#4dabf7", "gat": "#1c7ed6", "gat_unc": "#e8590c"}
SET_TITLES = {"test": "normal day", "test_more": "more orders (30)", "test_traffic": "worse traffic"}


def bar_metric(summary, metric, ylabel, path=None):
    sets = [s for s in ["test", "test_more", "test_traffic"] if any(r["set"] == s for r in summary)]
    fig, axes = plt.subplots(1, len(sets), figsize=(4.3 * len(sets), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, sets):
        rows = {r["key"]: r for r in summary if r["set"] == s}
        keys = [k for k in METHOD_ORDER if k in rows and metric in rows[k]]
        vals = [rows[k][metric] for k in keys]
        errs = [rows[k].get(metric + "_std", 0) for k in keys]
        ax.bar(range(len(keys)), vals, yerr=errs, color=[METHOD_COLORS[k] for k in keys], capsize=4)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([rows[k]["method"].replace("PPO + ", "PPO+\n").replace(" re-planning", "").replace("Nearest ", "Nearest\n")
                            for k in keys], fontsize=8)
        ax.set_title(SET_TITLES[s], fontsize=10)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylabel(ylabel)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def learning_curves(logs, path=None):
    """logs: {kind: [DataFrame-like dict of lists per seed]} with update, val_served_pct."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for kind, runs in logs.items():
        for k, (col, a) in enumerate([("val_served_pct", ax[0]), ("val_distance", ax[1])]):
            curves = [(np.array(r["update"]), np.array(r[col])) for r in runs if len(r[col])]
            if not curves:
                continue
            m = min(len(c[0]) for c in curves)
            x = curves[0][0][:m]
            y = np.stack([c[1][:m] for c in curves])
            a.plot(x, y.mean(0), color=METHOD_COLORS[kind], label=f"{POLICY_TITLES[kind]} ({len(curves)} seeds)")
            if len(curves) > 1:
                a.fill_between(x, y.mean(0) - y.std(0), y.mean(0) + y.std(0), color=METHOD_COLORS[kind], alpha=0.2)
    ax[0].set_ylabel("validation: orders served (%)")
    ax[1].set_ylabel("validation: distance")
    for a in ax:
        a.set_xlabel("PPO update")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def calibration_plot(reports, path=None):
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.plot([0.4, 1], [0.4, 1], "k--", lw=1, label="perfect")
    for name, rep in reports.items():
        ps = sorted(float(k) for k in rep["coverage"])
        ax.plot(ps, [rep["coverage"][str(p)] for p in ps], "o-", label=f"{name} (error {rep['calibration_error']:.3f})")
    ax.set_xlabel("promised interval coverage")
    ax.set_ylabel("actual coverage")
    ax.set_title("Travel-time uncertainty calibration", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig
