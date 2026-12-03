"""Query the traffic state of a video over a time-space region (Edie's generalized definitions).

Tool 1 stores, per direction, a grid of 5 s x 10 m cells with Edie density k (veh/km),
flow q (veh/h) and space-mean speed v (km/h), plus the fraction of each cell the drone
actually saw. Over a region made of several cells Edie's definitions still hold:

    k = total time spent / observed area,   q = total distance travelled / observed area,
    v = q / k   (space-mean speed),

so the region values are the area-weighted means of the cell k and q, and v follows
from them (NOT the plain mean of cell speeds).
"""
import json
from pathlib import Path

import numpy as np

from agent.harness import REG, TS_ROOT

CONGESTED_KMH = 40.0
CELL_AREA = None  # cells are equal-sized, so obs_frac is an area weight


def _grid(stem, direction):
    tag = "pos" if direction == "+" else "neg"
    f = TS_ROOT / stem / f"edie_grid_{tag}.npz"
    if not f.exists():
        return None
    g = np.load(f)
    return {k: g[k] for k in g.files}


def extent(video_id):
    """Time and road ranges the drone saw, per direction (for the UI defaults)."""
    v = REG[video_id]
    out = {}
    for d in ("+", "-"):
        g = _grid(v["stem"], d)
        if g is None:
            continue
        seen = ~np.isnan(g["k"])
        if not seen.any():
            continue
        it, ix = np.where(seen)
        out[d] = {"t": [float(g["t_edges"][it.min()]), float(g["t_edges"][it.max() + 1])],
                  "x": [float(g["x_edges"][ix.min()]), float(g["x_edges"][ix.max() + 1])],
                  "cell_s": float(g["t_edges"][1] - g["t_edges"][0]),
                  "cell_m": float(g["x_edges"][1] - g["x_edges"][0])}
    return out


def query(video_id, direction, t_from_s, t_to_s, x_from_m, x_to_m):
    """Edie k, q, v over the observed cells inside [t_from, t_to] x [x_from, x_to].

    Negative bounds mean 'no limit'. Returns a dict; raises ValueError on bad input.
    """
    if video_id not in REG:
        raise ValueError(f"unknown video_id {video_id}")
    if direction not in ("+", "-"):
        raise ValueError('direction must be "+" or "-"')
    g = _grid(REG[video_id]["stem"], direction)
    if g is None:
        raise ValueError(f"no traffic state for {video_id} direction {direction} "
                         "(too few vehicles that way, or tool 1 has not run)")
    te, xe = g["t_edges"], g["x_edges"]
    t0 = 0.0 if t_from_s < 0 else t_from_s
    t1 = float(te[-1]) if t_to_s < 0 else t_to_s
    x0 = 0.0 if x_from_m < 0 else x_from_m
    x1 = float(xe[-1]) if x_to_m < 0 else x_to_m
    if t1 <= t0 or x1 <= x0:
        raise ValueError("the 'to' bound must be larger than the 'from' bound")

    # a cell is inside if it overlaps the region
    rt = (te[1:] > t0) & (te[:-1] < t1)
    rx = (xe[1:] > x0) & (xe[:-1] < x1)
    sel = np.outer(rt, rx) & ~np.isnan(g["k"])
    res = {"video_id": video_id, "direction": direction,
           "region": {"t_s": [t0, t1], "x_m": [x0, x1]},
           "cells_in_region": int(np.outer(rt, rx).sum()), "cells_observed": int(sel.sum())}
    if not sel.any():
        ext = extent(video_id).get(direction)
        res["note"] = ("The drone did not see enough of that region (cells seen less than half "
                       "are left out)." + (f" It saw t={ext['t'][0]:.0f}-{ext['t'][1]:.0f} s, "
                                           f"x={ext['x'][0]:.0f}-{ext['x'][1]:.0f} m in this "
                                           "direction, but not every x at every t (the view moves)."
                                           if ext else ""))
        return res

    w = g["obs_frac"][sel]
    k = float(np.sum(g["k"][sel] * w) / np.sum(w))
    q = float(np.sum(g["q"][sel] * w) / np.sum(w))
    v = q / k if k > 0 else float("nan")
    it, ix = np.where(sel)
    vs = g["v"][sel]
    slow = int(np.sum(vs < CONGESTED_KMH))
    i_min = int(np.nanargmin(vs))
    i_kmax = int(np.nanargmax(g["k"][sel]))
    res.update({
        "density_veh_km": round(k, 1), "flow_veh_h": round(q), "space_mean_speed_kmh": round(v, 1),
        "state": ("congested" if v < CONGESTED_KMH else "free flow"),
        "congested_cells": slow,
        "slowest_cell": {"t_s": float(te[it[i_min]]), "x_m": float(xe[ix[i_min]]),
                         "speed_kmh": round(float(vs[i_min]), 1)},
        "densest_cell": {"t_s": float(te[it[i_kmax]]), "x_m": float(xe[ix[i_kmax]]),
                         "density_veh_km": round(float(g["k"][sel][i_kmax]), 1)},
        "max_vehicles_in_one_cell": int(np.nanmax(g["n_veh"][sel])),
    })
    return res


def query_text(video_id, direction, t_from_s, t_to_s, x_from_m, x_to_m):
    """Text form for the agent."""
    r = query(video_id, direction, t_from_s, t_to_s, x_from_m, x_to_m)
    reg = r["region"]
    head = (f"{video_id} direction {direction}, t={reg['t_s'][0]:.0f}-{reg['t_s'][1]:.0f} s, "
            f"x={reg['x_m'][0]:.0f}-{reg['x_m'][1]:.0f} m: {r['cells_observed']} of "
            f"{r['cells_in_region']} cells (5 s x 10 m) observed.")
    if "note" in r:
        return head + " " + r["note"]
    return (head + f" Edie density {r['density_veh_km']} veh/km, flow {r['flow_veh_h']} veh/h "
            f"(all lanes), space-mean speed {r['space_mean_speed_kmh']} km/h -> {r['state']} "
            f"(threshold {CONGESTED_KMH:g} km/h). Congested cells: {r['congested_cells']}. "
            f"Slowest cell {r['slowest_cell']['speed_kmh']} km/h at t={r['slowest_cell']['t_s']:.0f} s, "
            f"x={r['slowest_cell']['x_m']:.0f} m; densest cell {r['densest_cell']['density_veh_km']} "
            f"veh/km at t={r['densest_cell']['t_s']:.0f} s, x={r['densest_cell']['x_m']:.0f} m. "
            "Scale assumes a 4.5 m median car.")


if __name__ == "__main__":
    vid = next(k for k, v in REG.items() if "Road_Ranger_3" in v["stem"])
    print(json.dumps(query(vid, "-", 20, 40, 230, 270), indent=1))
    print(query_text(vid, "-", -1, -1, -1, -1))
