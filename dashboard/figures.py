"""Two-panel figure for the dashboard: time-space diagram + flow-density diagram.

Drawn from tool 1's saved trajectories and Edie grid, so no video is re-processed.
Tool 1's own 6-panel figure is left as it is (the agent and the deck use it).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from traffic_state.incident import load_tool1
from traffic_state.tool import SPEED_CMAP, SPEED_MAX


def two_panel(out_dir, direction):
    """Write and return out_dir/dashboard_<pos|neg>.png (cached)."""
    tag = "pos" if direction == "+" else "neg"
    path = out_dir / f"dashboard_{tag}.png"
    src = out_dir / f"edie_grid_{tag}.npz"
    if path.exists() and path.stat().st_mtime >= src.stat().st_mtime:
        return path
    d = +1 if direction == "+" else -1
    traj, fp, meta = load_tool1(out_dir)
    g = np.load(src)

    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), constrained_layout=True,
                           gridspec_kw={"width_ratios": [1.35, 1]})
    T = meta["duration_s"]
    tf = np.arange(fp[d].shape[0]) / meta["fps"]

    # time-space diagram, trajectories coloured by speed
    a = ax[0]
    a.fill_between(tf, fp[d][:, 0], fp[d][:, 1], color="0.92", lw=0, label="camera view")
    segs, cols = [], []
    for tr in traj:
        if tr["dir"] != d or len(tr["t"]) < 2:
            continue
        p = np.stack([tr["t"], tr["x"]], 1)
        segs.append(np.stack([p[:-1], p[1:]], 1))
        cols.append(tr["v"][:-1] * 3.6)
    if segs:
        lc = LineCollection(np.concatenate(segs), cmap=SPEED_CMAP, linewidths=1.3)
        lc.set_array(np.concatenate(cols))
        lc.set_clim(0, SPEED_MAX)
        a.add_collection(lc)
        fig.colorbar(lc, ax=a, label="speed (km/h)", pad=0.01)
    a.set(xlim=(0, T), ylim=(0, fp[d][:, 1].max()), xlabel="time (s)",
          ylabel="distance along road (m)", title="Time-space diagram")
    a.legend(loc="upper left", fontsize=9, frameon=False)

    # flow-density diagram, one dot per observed Edie cell
    a = ax[1]
    k, q, v = g["k"].ravel(), g["q"].ravel(), g["v"].ravel()
    ok = np.isfinite(k) & np.isfinite(q) & (k > 0)
    sc = a.scatter(k[ok], q[ok], c=v[ok], cmap=SPEED_CMAP, vmin=0, vmax=SPEED_MAX,
                   s=34, edgecolors="white", linewidths=0.6)
    fig.colorbar(sc, ax=a, label="speed (km/h)", pad=0.01)
    cs = float(g["t_edges"][1] - g["t_edges"][0])
    cm = float(g["x_edges"][1] - g["x_edges"][0])
    a.set(xlabel="density k (veh/km, all lanes)", ylabel="flow q (veh/h, all lanes)",
          title=f"Flow-density, one dot per {cs:g} s x {cm:g} m cell (Edie)",
          xlim=(0, None), ylim=(0, None))
    a.grid(alpha=0.25)

    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
