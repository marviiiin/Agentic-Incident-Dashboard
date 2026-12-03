"""Tool: thermal drone video -> traffic state diagram.

Usable from the command line, from Python, and as an agent tool (the function
docstring is what the model reads; the result is a short text).

    python -m traffic_state.tool --video path/to/video.MP4
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from .edie import edie_grid, speed_timeseries
from .geometry import build_trajectories
from .tracks import extract_tracks

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DETECTOR = PROJECT / "best_detector.pt"
OUT_ROOT = PROJECT / "results" / "traffic_state"

SPEED_CMAP = "RdBu"          # red = slow, blue = fast, neutral middle
SPEED_MAX = 120.0            # km/h colour scale
CONGESTED_KMH = 40.0         # below this a cell counts as congested


def _plot(name, d, traj, fp, grid, ts, meta, path):
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5), constrained_layout=True)
    fig.suptitle(f"{name}  -  direction {'+' if d > 0 else '-'}  "
                 f"({meta['scale_source']}; {meta['m_per_px']*100:.1f} cm/px)", fontsize=11)
    T = meta["duration_s"]
    tf = np.arange(fp[d].shape[0]) / meta["fps"]

    # (a) time-space diagram, trajectories coloured by speed
    a = ax[0, 0]
    a.fill_between(tf, fp[d][:, 0], fp[d][:, 1], color="0.92", lw=0, label="camera view")
    segs, cols = [], []
    for tr in traj:
        if tr["dir"] != d or len(tr["t"]) < 2:
            continue
        p = np.stack([tr["t"], tr["x"]], 1)
        segs.append(np.stack([p[:-1], p[1:]], 1))
        cols.append(tr["v"][:-1] * 3.6)
    if segs:
        lc = LineCollection(np.concatenate(segs), cmap=SPEED_CMAP, linewidths=1.2)
        lc.set_array(np.concatenate(cols))
        lc.set_clim(0, SPEED_MAX)
        a.add_collection(lc)
        fig.colorbar(lc, ax=a, label="speed (km/h)")
    a.set(xlim=(0, T), ylim=(0, fp[d][:, 1].max()), xlabel="time (s)",
          ylabel="distance along road (m)", title="(a) Time-space diagram")
    a.legend(loc="upper left", fontsize=8, frameon=False)

    ext = [grid["t_edges"][0], grid["t_edges"][-1], grid["x_edges"][0], grid["x_edges"][-1]]

    def heat(a, Z, cmap, lab, title, vmin=None, vmax=None):
        im = a.imshow(Z.T, origin="lower", aspect="auto", extent=ext, cmap=cmap,
                      vmin=vmin, vmax=vmax, interpolation="nearest")
        a.set_facecolor("0.85")
        fig.colorbar(im, ax=a, label=lab)
        a.set(xlabel="time (s)", ylabel="distance along road (m)", title=title)

    cs, cm = grid["cell_s"], grid["cell_m"]
    heat(ax[0, 1], grid["v"], SPEED_CMAP, "km/h",
         f"(b) Edie space-mean speed ({cs:g} s x {cm:g} m cells)", 0, SPEED_MAX)
    heat(ax[0, 2], grid["k"], "Blues", "veh/km (all lanes)", "(c) Edie density")
    heat(ax[1, 0], grid["q"], "Blues", "veh/h (all lanes)", "(d) Edie flow")

    # (e) flow-density scatter (fundamental diagram)
    a = ax[1, 1]
    k, q, v = grid["k"].ravel(), grid["q"].ravel(), grid["v"].ravel()
    ok = np.isfinite(k) & np.isfinite(q) & (k > 0)
    sc = a.scatter(k[ok], q[ok], c=v[ok], cmap=SPEED_CMAP, vmin=0, vmax=SPEED_MAX,
                   s=28, edgecolors="white", linewidths=0.6)
    fig.colorbar(sc, ax=a, label="speed (km/h)")
    a.set(xlabel="density k (veh/km, all lanes)", ylabel="flow q (veh/h, all lanes)",
          title="(e) Flow-density, one dot per observed cell", xlim=(0, None), ylim=(0, None))
    a.grid(alpha=0.25)

    # (f) space-mean speed over time
    a = ax[1, 2]
    t_mid, vs, nv = ts
    a.plot(t_mid, vs, color="#1f4e79", lw=2)
    a.axhline(CONGESTED_KMH, color="0.5", ls="--", lw=1)
    a.text(0.5, CONGESTED_KMH + 2, f"{CONGESTED_KMH:g} km/h", color="0.4", fontsize=8)
    a.set(xlabel="time (s)", ylabel="space-mean speed in view (km/h)",
          title="(f) Space-mean speed of vehicles in view", xlim=(0, T), ylim=(0, SPEED_MAX))
    a.grid(alpha=0.25)

    fig.savefig(path, dpi=130)
    plt.close(fig)


def _summarise(d, traj, grid, ts, meta):
    """Numbers an engineer (or an agent) needs, in plain units."""
    trs = [t for t in traj if t["dir"] == d]
    v, k, q = grid["v"], grid["k"], grid["q"]
    obs = np.isfinite(v)
    t_mid, vs, nv = ts
    cong = obs & (v < CONGESTED_KMH)
    out = {
        "direction": "+" if d > 0 else "-",
        "vehicles": len({t["id"] for t in trs}),
        "road_seen_m": float(grid["x_edges"][-1]),
        "median_speed_kmh": float(np.nanmedian(np.concatenate([t["v"] for t in trs])) * 3.6) if trs else None,
        "p85_speed_kmh": float(np.nanpercentile(np.concatenate([t["v"] for t in trs]), 85) * 3.6) if trs else None,
        "min_space_mean_speed_kmh": float(np.nanmin(vs)) if np.isfinite(vs).any() else None,
        "max_density_veh_km": float(np.nanmax(k)) if np.isfinite(k).any() else None,
        "max_flow_veh_h": float(np.nanmax(q)) if np.isfinite(q).any() else None,
        "observed_cells": int(obs.sum()),
        "congested_cells": int(cong.sum()),
    }
    if cong.any():
        it, ix = np.where(cong)
        out["first_congested_cell"] = {"t_s": float(grid["t_edges"][it.min()]),
                                       "x_m": float(grid["x_edges"][ix[it == it.min()].min()])}
    # stopped vehicles: on screen >= 5 s with median speed < 5 km/h
    stopped = [t for t in trs if t["t"][-1] - t["t"][0] >= 5 and np.median(t["v"]) * 3.6 < 5]
    out["stopped_vehicles"] = [{"id": t["id"], "from_s": round(float(t["t"][0]), 1),
                                "to_s": round(float(t["t"][-1]), 1),
                                "x_m": round(float(np.median(t["x"])), 1),
                                "lateral_m": round(float(np.median(t["y"])), 1)} for t in stopped]
    return out


def build_traffic_state_diagram(video_path, detector_path=None, direction="both",
                                cell_seconds=5.0, cell_meters=10.0, m_per_px=None,
                                device=None, force=False):
    """Turn a thermal drone video into a traffic state diagram for each travel direction.

    Runs the trained vehicle detector and tracker on the video, removes the drone's
    own motion, converts pixels to meters, and computes Edie's space-mean speed,
    density and flow on a grid of time-space cells. Saves a 6-panel figure
    (time-space diagram, speed/density/flow maps, flow-density scatter, speed over
    time) and a JSON of the numbers. Returns a short text summary.

    Inputs: video_path (a .MP4); direction "both", "+" or "-"; cell_seconds 2-30 s;
    cell_meters 5-50 m; m_per_px only if the ground scale is known.

    How far to trust the result:
    - The camera sees only about 30-60 m of road, so a queue longer than that is
      seen only as it passes through the view. Check road_seen_m.
    - Meters come from assuming the median car is 4.5 m long. All speeds, densities
      and flows scale with that guess (a 10% error is a 10% error).
    - Density and flow are for ALL lanes of one direction together.
    - Cells seen for less than half their area are left blank, not filled.
    - Read the warnings before trusting a number.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        return f"Rejected: no video at {video_path}."
    if not 2 <= cell_seconds <= 30:
        return "Rejected: cell_seconds must be 2-30 s."
    if not 5 <= cell_meters <= 50:
        return "Rejected: cell_meters must be 5-50 m."
    if direction not in ("both", "+", "-"):
        return 'Rejected: direction must be "both", "+" or "-".'
    detector_path = Path(detector_path or DEFAULT_DETECTOR)
    if not detector_path.exists():
        return f"Rejected: no detector weights at {detector_path}."

    out_dir = OUT_ROOT / video_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    trk = extract_tracks(video_path, detector_path, out_dir, device=device, force=force)
    if trk["det"].shape[0] == 0:
        return "No vehicles detected in this video."
    geo = build_trajectories(trk, m_per_px=m_per_px)
    traj, fp, meta = geo["trajectories"], geo["footprint"], geo["meta"]

    for old in list(out_dir.glob("traffic_state_*.png")) + list(out_dir.glob("edie_grid_*.npz")):
        old.unlink()                                  # no stale figures from earlier runs
    dirs = [+1, -1] if direction == "both" else [+1 if direction == "+" else -1]
    results, lines = [], []
    for d in dirs:
        if sum(t["dir"] == d for t in traj) < 3:
            continue
        grid = edie_grid(traj, fp, meta["fps"], d, cell_seconds, cell_meters)
        ts = speed_timeseries(traj, fp, meta["fps"], d)
        tag = "pos" if d > 0 else "neg"
        fig_path = out_dir / f"traffic_state_{tag}.png"
        _plot(video_path.stem, d, traj, fp, grid, ts, meta, fig_path)
        s = _summarise(d, traj, grid, ts, meta)
        s["figure"] = str(fig_path)
        results.append(s)
        np.savez_compressed(out_dir / f"edie_grid_{tag}.npz",
                            **{k: v for k, v in grid.items() if isinstance(v, np.ndarray)})
        lines.append(
            f"Direction {s['direction']}: {s['vehicles']} vehicles over {meta['duration_s']:.0f} s, "
            f"{s['road_seen_m']:.0f} m of road seen. Median speed {s['median_speed_kmh']:.0f} km/h "
            f"(85th pct {s['p85_speed_kmh']:.0f}); lowest space-mean speed in view "
            f"{s['min_space_mean_speed_kmh']:.0f} km/h; max density {s['max_density_veh_km']:.0f} veh/km; "
            f"max flow {s['max_flow_veh_h']:.0f} veh/h. Congested cells (<{CONGESTED_KMH:g} km/h): "
            f"{s['congested_cells']}/{s['observed_cells']}"
            + (f", first at t={s['first_congested_cell']['t_s']:.0f} s, x={s['first_congested_cell']['x_m']:.0f} m"
               if "first_congested_cell" in s else "")
            + f". Stopped vehicles (>=5 s, <5 km/h): {len(s['stopped_vehicles'])}"
            + "".join(f"; id {v['id']} at x={v['x_m']} m from {v['from_s']}-{v['to_s']} s"
                      for v in s["stopped_vehicles"][:5])
            + f". Figure: {fig_path}")

    # trajectories for the next tool (incident detection) and for re-plotting
    np.savez_compressed(out_dir / "trajectories.npz",
                        **{f"{i}_{k}": v for i, t in enumerate(traj)
                           for k, v in t.items() if isinstance(v, np.ndarray)},
                        ids=np.array([t["id"] for t in traj]),
                        dirs=np.array([t["dir"] for t in traj]),
                        fp_pos=fp[+1], fp_neg=fp[-1])
    with open(out_dir / "summary.json", "w") as f:
        json.dump({"video": str(video_path), "meta": meta, "directions": results}, f, indent=2)

    if not lines:
        return "Fewer than 3 usable trajectories in every direction; no diagram made."
    head = (f"{video_path.name}: scale {meta['m_per_px']*100:.1f} cm/px ({meta['scale_source']}); "
            f"camera fit good on {meta['camera_fit_ok_frac']:.0%} of frames.")
    warn = ("WARNINGS: " + " ".join(meta["warnings"])) if meta["warnings"] else "No warnings."
    return "\n".join([head, *lines, warn])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True)
    p.add_argument("--detector", default=None)
    p.add_argument("--direction", default="both")
    p.add_argument("--cell-seconds", type=float, default=5.0)
    p.add_argument("--cell-meters", type=float, default=10.0)
    p.add_argument("--m-per-px", type=float, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--force", action="store_true", help="re-run detection/tracking")
    a = p.parse_args()
    print(build_traffic_state_diagram(a.video, a.detector, a.direction, a.cell_seconds,
                                      a.cell_meters, a.m_per_px, a.device, a.force))


if __name__ == "__main__":
    main()
