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
