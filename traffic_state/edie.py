"""Edie's generalized definitions on a time-space grid (Laval, Traffic Flow Theory, 1.3.1).

For a region A:  k = TTT(A)/|A|,  q = TTD(A)/|A|,  v = q/k = TTD/TTT.

With a moving drone only part of each cell was seen, so |A| is the OBSERVED
area: sum over frames of dt * (overlap of the camera footprint with the cell).
Vehicles are counted only while inside that footprint, so numerator and
denominator describe the same region.
"""

import numpy as np


def edie_grid(trajectories, footprint, fps, direction, cell_s=5.0, cell_m=10.0,
              min_obs_frac=0.5):
    """Return dict of 2-D arrays indexed [time_bin, space_bin].

    k (veh/km), q (veh/h), v (km/h), obs_frac (0..1), n_veh (vehicles touching
    the cell), plus bin edges t_edges (s) and x_edges (m). Cells observed less
    than min_obs_frac of their area are set to NaN.
    """
    fp = footprint[direction]
    F = fp.shape[0]
    dt = 1.0 / fps
    T_end = F * dt
    X_end = fp[:, 1].max()
    t_edges = np.arange(0, T_end + cell_s, cell_s)
    x_edges = np.arange(0, X_end + cell_m, cell_m)
    nt, nx = len(t_edges) - 1, len(x_edges) - 1

    # observed area per cell (s*m)
    area = np.zeros((nt, nx))
    tf = np.arange(F) * dt
    ti = np.clip((tf // cell_s).astype(int), 0, nt - 1)
    for j in range(nx):
        ov = np.clip(np.minimum(fp[:, 1], x_edges[j + 1]) -
                     np.maximum(fp[:, 0], x_edges[j]), 0, None)
        area[:, j] = np.bincount(ti, weights=ov * dt, minlength=nt)

    ttt = np.zeros((nt, nx))   # veh*s
    ttd = np.zeros((nt, nx))   # veh*m
    touch = [[set() for _ in range(nx)] for _ in range(nt)]
    for tr in trajectories:
        if tr["dir"] != direction:
            continue
        f = np.round(tr["t"] * fps).astype(int)
        lo, hi = fp[np.clip(f, 0, F - 1), 0], fp[np.clip(f, 0, F - 1), 1]
        keep = (tr["x"] >= lo) & (tr["x"] <= hi)
        if keep.sum() < 2:
            continue
        t, x, v = tr["t"][keep], tr["x"][keep], tr["v"][keep]
        it = np.clip((t // cell_s).astype(int), 0, nt - 1)
        ix = np.clip((x // cell_m).astype(int), 0, nx - 1)
        np.add.at(ttt, (it, ix), dt)
        np.add.at(ttd, (it, ix), v * dt)
        for a, b in set(zip(it.tolist(), ix.tolist())):
            touch[a][b].add(tr["id"])

    full = cell_s * cell_m
    obs_frac = area / full
    with np.errstate(invalid="ignore", divide="ignore"):
        k = ttt / area * 1000.0                 # veh/km
        q = ttd / area * 3600.0                 # veh/h
        v = np.where(ttt > 0, ttd / ttt * 3.6, np.nan)  # km/h
    bad = obs_frac < min_obs_frac
    for a in (k, q, v):
        a[bad] = np.nan
    n_veh = np.array([[len(c) for c in row] for row in touch], dtype=float)
    n_veh[bad] = np.nan
    return {"k": k, "q": q, "v": v, "obs_frac": obs_frac, "n_veh": n_veh,
            "t_edges": t_edges, "x_edges": x_edges,
            "cell_s": cell_s, "cell_m": cell_m}


def speed_timeseries(trajectories, footprint, fps, direction, bin_s=2.0):
    """Space-mean speed (km/h) and vehicle count inside the camera view per time bin.

    Space-mean (Edie) speed = total distance / total time of all vehicles in view,
    not the average of spot speeds (time-mean speed is biased high, Laval eq. 1.48).
    """
    fp = footprint[direction]
    F = fp.shape[0]
    nb = int(np.ceil(F / fps / bin_s))
    dist = np.zeros(nb)
    time = np.zeros(nb)
    for tr in trajectories:
        if tr["dir"] != direction:
            continue
        b = np.clip((tr["t"] // bin_s).astype(int), 0, nb - 1)
        np.add.at(dist, b, tr["v"] / fps)
        np.add.at(time, b, 1.0 / fps)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(time > 0, dist / time * 3.6, np.nan)
    n_in_view = time / bin_s                     # average vehicles in view
    t_mid = (np.arange(nb) + 0.5) * bin_s
    return t_mid, v, n_in_view
