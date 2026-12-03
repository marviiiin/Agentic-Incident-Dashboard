"""Tool 2: traffic state diagram -> incident? when? where? impact?

Reads the outputs of tool 1 (trajectories.npz, summary.json) and applies
kinematic-wave reasoning (Laval, Traffic Flow Theory, Ex. 2.1 and Ch. 3):

  Evidence of an INCIDENT (a fixed bottleneck that should not be there)
    E1 obstruction: a vehicle stays stopped (90% of its samples < 5 km/h, seen
       for >= 5 s, so it never moves off as a queued car would) while other
       vehicles in the same direction keep passing it (> 20 km/h). Something
       is occupying road space; traffic is not simply queued.
    E2 active bottleneck: within one moment of the drone's view, traffic is
       queued upstream (< 40 km/h) and discharging freely downstream (> 60 km/h).
       Ordinary congestion is slow on both sides; a capacity drop at a point
       (n-1 lanes, Ex. 2.1) leaves queue upstream and free flow downstream.
    E3 lane avoidance: the lateral lane of an obstruction is empty of moving
       traffic around it (vehicles merge away from the blocked lane).

  CONGESTION: low speeds over most of what was seen, without E1/E2.
  NORMAL: neither.

  Impact (Ch. 2.8 / 3): total delay inside the observed region
    delay = TTT - TTD / v_free  (veh*s),   v_free = free-flow speed estimate,
  plus delay per vehicle and the extra travel time per km (pace difference).

Thresholds are written once, here, so they can be argued in the defense.
"""

import json
from pathlib import Path

import numpy as np

STOP_KMH = 5.0
STOP_S = 5.0
PASSING_KMH = 20.0
QUEUE_KMH = 40.0
FREE_KMH = 60.0
DEFAULT_VFREE_KMH = 100.0
CONGESTED_FRAC = 0.30


def load_tool1(out_dir):
    out_dir = Path(out_dir)
    z = np.load(out_dir / "trajectories.npz")
    ids, dirs = z["ids"], z["dirs"]
    trajs = []
    for i in range(len(ids)):
        trajs.append({"id": int(ids[i]), "dir": int(dirs[i]),
                      "t": z[f"{i}_t"], "x": z[f"{i}_x"], "y": z[f"{i}_y"], "v": z[f"{i}_v"]})
    fp = {+1: z["fp_pos"], -1: z["fp_neg"]}
    meta = json.loads((out_dir / "summary.json").read_text())["meta"]
    return trajs, fp, meta


def _at(tr, t0, t1):
    m = (tr["t"] >= t0) & (tr["t"] < t1)
    return m


def analyse_direction(trajs, fp, meta, d, bin_s=2.0):
    fps = meta["fps"]
    T = meta["duration_s"]
    trs = [t for t in trajs if t["dir"] == d]
    ev = {"direction": "+" if d > 0 else "-", "vehicles": len(trs)}
    if len(trs) < 3:
        ev["usable"] = False
        return ev
    ev["usable"] = True

    # ---- free-flow speed: 85th pct of vehicle median speeds above 60 km/h
    meds = np.array([np.median(t["v"]) * 3.6 for t in trs])
    fast = meds[meds > FREE_KMH]
    vfree = float(np.percentile(fast, 85)) if len(fast) >= 5 else DEFAULT_VFREE_KMH
    ev["v_free_kmh"] = round(vfree, 1)
    ev["v_free_source"] = "85th pct of free vehicles" if len(fast) >= 5 else "default 100 km/h"

    # ---- E1: obstruction (stopped vehicle with traffic passing it)
    obstructions = []
    for s in trs:
        dur = s["t"][-1] - s["t"][0]
        # an obstruction never moves while in view; a queued car moves off again
        if dur < STOP_S or np.percentile(s["v"], 90) * 3.6 >= STOP_KMH:
            continue
        t0, t1 = s["t"][0], s["t"][-1]
        xs, ys = np.median(s["x"]), np.median(s["y"])
        passing, lat_others = 0, []
        for o in trs:
            if o is s:
                continue
            m = _at(o, t0, t1)
            if m.sum() < 3:
                continue
            if np.median(o["v"][m]) * 3.6 > PASSING_KMH and o["x"][m].min() < xs < o["x"][m].max():
                passing += 1
                lat_others.append(np.median(o["y"][m]))
        if passing >= 2:
            # lane avoidance: how close do passing vehicles come laterally?
            gap = float(np.min(np.abs(np.array(lat_others) - ys))) if lat_others else None
            obstructions.append({"id": s["id"], "t_start_s": round(float(t0), 1),
                                 "t_end_s": round(float(t1), 1),
                                 "visible_s": round(float(dur), 1),
                                 "x_m": round(float(xs), 1), "lateral_m": round(float(ys), 1),
                                 "vehicles_passing": passing,
                                 "closest_passing_lateral_gap_m": None if gap is None else round(gap, 1)})
    ev["obstructions"] = obstructions

    # ---- per time bin: queue-upstream / free-downstream split inside the view
    nb = int(np.ceil(T / bin_s))
    bottleneck_bins = []
    slow_bins = 0
    seen_bins = 0
    bin_speed = np.full(nb, np.nan)
    for b in range(nb):
        t0, t1 = b * bin_s, (b + 1) * bin_s
        pts = [(np.median(t["x"][m]), np.median(t["v"][m]) * 3.6)
               for t in trs for m in [_at(t, t0, t1)] if m.sum() >= 3]
        if len(pts) < 2:
            continue
        seen_bins += 1
        p = np.array(pts)
        bin_speed[b] = np.median(p[:, 1])
        if bin_speed[b] < QUEUE_KMH:
            slow_bins += 1
        order = np.argsort(p[:, 0])
        p = p[order]
        # best split: upstream all slow, downstream all fast
        for k in range(1, len(p)):
            up, dn = p[:k, 1], p[k:, 1]
            if np.median(up) < QUEUE_KMH and np.median(dn) > FREE_KMH and len(up) >= 1 and len(dn) >= 1:
                bottleneck_bins.append({"t_s": t0, "x_m": float((p[k - 1, 0] + p[k, 0]) / 2),
                                        "v_up": float(np.median(up)), "v_down": float(np.median(dn))})
                break
    ev["seen_time_bins"] = seen_bins
    ev["slow_fraction"] = round(slow_bins / max(seen_bins, 1), 2)

    # E2 must persist (>= 3 bins = 6 s) and stay at roughly one place (fixed bottleneck)
    e2 = None
    if len(bottleneck_bins) >= 3:
        xs = np.array([b["x_m"] for b in bottleneck_bins])
        ts = np.array([b["t_s"] for b in bottleneck_bins])
        spread = float(np.percentile(xs, 75) - np.percentile(xs, 25))
        slope = float(np.polyfit(ts, xs, 1)[0]) if len(set(ts)) > 1 else 0.0
        e2 = {"bins": len(bottleneck_bins), "first_t_s": float(ts.min()),
              "x_median_m": round(float(np.median(xs)), 1), "x_spread_m": round(spread, 1),
              "boundary_speed_kmh": round(slope * 3.6, 1),
              "v_upstream_kmh": round(float(np.median([b["v_up"] for b in bottleneck_bins])), 1),
              "v_downstream_kmh": round(float(np.median([b["v_down"] for b in bottleneck_bins])), 1)}
        # a fixed incident bottleneck: boundary nearly stationary (|s| < 10 km/h)
        e2["stationary"] = abs(e2["boundary_speed_kmh"]) < 10 and spread < 25
    ev["active_bottleneck"] = e2

    # ---- impact: delay in the observed region (Laval 2.8)
    ttt = sum(len(t["t"]) / fps for t in trs)                    # veh*s
    ttd = sum(float(np.sum(t["v"]) / fps) for t in trs)          # veh*m
    delay = max(ttt - ttd / (vfree / 3.6), 0.0)
    ev["impact"] = {
        "total_time_veh_s": round(ttt, 1), "total_distance_veh_km": round(ttd / 1000, 3),
        "space_mean_speed_kmh": round(ttd / ttt * 3.6, 1) if ttt > 0 else None,
        "total_delay_veh_s": round(delay, 1),
        "delay_per_vehicle_s": round(delay / len(trs), 1),
        "extra_travel_time_s_per_km": round((ttt / ttd - 1 / (vfree / 3.6)) * 1000, 1) if ttd > 0 else None,
    }
    ev["speed_by_time_kmh"] = [None if not np.isfinite(v) else round(float(v), 1) for v in bin_speed]
    return ev


def decide(evs):
    """Combine both directions into one label with reasons and a confidence."""
    reasons, score = [], 0.0
    first_t, where = None, None
    for ev in evs:
        if not ev.get("usable"):
            continue
        tag = f"dir {ev['direction']}"
        if ev["obstructions"]:
            o = max(ev["obstructions"], key=lambda o: o["visible_s"] * o["vehicles_passing"])
            reasons.append(f"{tag}: vehicle {o['id']} stopped {o['visible_s']} s at x={o['x_m']} m "
                           f"while {o['vehicles_passing']} vehicles passed it (obstruction)")
            score += 0.6 + min(0.3, 0.05 * o["vehicles_passing"])
            if first_t is None or o["t_start_s"] < first_t:
                first_t, where = o["t_start_s"], (ev["direction"], o["x_m"])
        b = ev["active_bottleneck"]
        if b and b["stationary"]:
            reasons.append(f"{tag}: queue upstream ({b['v_upstream_kmh']} km/h) and free flow "
                           f"downstream ({b['v_downstream_kmh']} km/h) split at x~{b['x_median_m']} m "
                           f"for {b['bins']*2} s (fixed active bottleneck)")
            score += 0.5
            if first_t is None or b["first_t_s"] < first_t:
                first_t, where = b["first_t_s"], (ev["direction"], b["x_median_m"])
        elif b:
            reasons.append(f"{tag}: queue/free-flow boundary seen but moving at "
                           f"{b['boundary_speed_kmh']} km/h (a travelling wave, not a fixed bottleneck)")
            score += 0.15
    slow = max((ev["slow_fraction"] for ev in evs if ev.get("usable")), default=0)
    if score >= 0.5:
        label = "incident"
        conf = min(0.95, 0.5 + score / 2)
    elif slow >= CONGESTED_FRAC:
        label = "congestion"
        conf = 0.5 + 0.4 * min(1, slow) - score / 2
        reasons.append(f"slow (<{QUEUE_KMH:g} km/h) during {slow:.0%} of observed time, "
                       "with no obstruction or fixed bottleneck")
    else:
        label = "normal"
        conf = 0.9 - score - slow
        reasons.append(f"traffic slow only {slow:.0%} of the time; no obstruction seen")
    return {"label": label, "confidence": round(float(np.clip(conf, 0.05, 0.95)), 2),
            "incident_start_s": first_t, "incident_location": where, "reasons": reasons}


def detect_incident(out_dir):
    """Run tool 2 on a folder produced by tool 1. Returns (decision, evidence)."""
    trajs, fp, meta = load_tool1(out_dir)
    evs = [analyse_direction(trajs, fp, meta, d) for d in (+1, -1)]
    dec = decide(evs)
    result = {"decision": dec, "evidence": evs, "meta_warnings": meta.get("warnings", [])}
    (Path(out_dir) / "incident.json").write_text(json.dumps(result, indent=2))
    return dec, evs


def format_text(name, dec, evs, warnings=()):
    lines = [f"{name}: {dec['label'].upper()} (confidence {dec['confidence']})"]
    if dec["incident_start_s"] is not None:
        lines.append(f"Incident evidence first seen at t={dec['incident_start_s']} s, "
                     f"direction {dec['incident_location'][0]}, x={dec['incident_location'][1]} m "
                     "(x measured along the road from the most upstream point the drone saw).")
    lines += ["- " + r for r in dec["reasons"]]
    for ev in evs:
        if ev.get("usable"):
            im = ev["impact"]
            lines.append(f"Impact dir {ev['direction']}: {ev['vehicles']} vehicles, space-mean speed "
                         f"{im['space_mean_speed_kmh']} km/h vs free-flow {ev['v_free_kmh']} km/h "
                         f"({ev['v_free_source']}); delay {im['total_delay_veh_s']} veh-s in view "
                         f"({im['delay_per_vehicle_s']} s/vehicle, +{im['extra_travel_time_s_per_km']} s/km).")
    if warnings:
        lines.append("WARNINGS: " + " ".join(warnings))
    lines.append("Limits: the drone sees ~30-60 m at a time, so the start time is when the "
                 "evidence first came into view, not necessarily when the incident began.")
    return "\n".join(lines)
