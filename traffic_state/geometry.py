"""From tracked pixels to road coordinates: x along travel (m), y lateral (m), t (s).

Steps
  1. Map each detection into the reference frame with the camera transform.
  2. Scale pixels -> meters from the median passenger-car length (no altitude
     or lens data is stored with DARTS videos; 4.5 m is the assumed length).
  3. Find the road axis from vehicle displacement directions.
  4. Split the two travel directions; x increases in the direction of travel.
  5. Clean and smooth each trajectory; compute speed.
  6. Record which stretch of road the camera saw at each moment (footprint),
     so that Edie's definitions only divide by the area actually observed.
"""

import numpy as np
from scipy.signal import savgol_filter

CAR_LENGTH_M = 4.5          # assumed typical passenger car length
MAX_SPEED_MS = 50.0         # 180 km/h: anything faster is a tracking error
EDGE_MARGIN = 0.06          # ignore the outer 6% of the frame (cut vehicles)


def _to_ref(T, px, py):
    """Apply per-row 3x3 transforms T (N,3,3) to points (N,)."""
    v = np.stack([px, py, np.ones_like(px)], axis=1)[:, :, None]
    r = (T @ v)[:, :, 0]
    return r[:, 0] / r[:, 2], r[:, 1] / r[:, 2]


def estimate_scale(det, axis_angle_deg):
    """Meters per pixel from the median car length (long box side).

    Uses the lower-middle of the per-track lengths so trucks do not inflate
    it. Returns (m_per_px, median_car_px).
    """
    tids = det[:, 1].astype(int)
    long_side = np.maximum(det[:, 4], det[:, 5])
    per_track = [np.median(long_side[tids == t]) for t in np.unique(tids) if t >= 0
                 and (tids == t).sum() >= 10]
    if len(per_track) < 3:
        per_track = list(long_side)
    car_px = float(np.percentile(per_track, 40))
    return CAR_LENGTH_M / car_px, car_px


def build_trajectories(trk, m_per_px=None, min_seconds=1.0):
    """Return a dict with per-direction trajectories in road coordinates.

    trajectories: list of dicts {id, dir, t, x, y, v}  (s, m, m, m/s)
    footprint:    per direction, (F, 2) observed [x_min, x_max] per frame
    meta:         scale, axis, warnings
    """
    det, cam = trk["det"], trk["cam"]
    fps = float(trk["fps"])
    W, H = int(trk["width"]), int(trk["height"])
    warnings = []

    det = det[det[:, 1] >= 0]                      # tracked detections only
    # drop detections touching the frame edge (partially visible vehicles)
    mx, my = EDGE_MARGIN * W, EDGE_MARGIN * H
    inside = ((det[:, 2] > mx) & (det[:, 2] < W - mx) &
              (det[:, 3] > my) & (det[:, 3] < H - my))
    det = det[inside]
    frames = det[:, 0].astype(int)
    rx, ry = _to_ref(cam[frames], det[:, 2], det[:, 3])

    # --- road axis from track displacement directions (sign-invariant PCA)
    tids = det[:, 1].astype(int)
    vecs = []
    for t in np.unique(tids):
        m = tids == t
        if m.sum() < fps * min_seconds:
            continue
        d = np.array([rx[m][-1] - rx[m][0], ry[m][-1] - ry[m][0]])
        if np.hypot(*d) > 20:                      # moved > 20 px
            vecs.append(d / np.hypot(*d))
    if len(vecs) < 3:
        warnings.append("Fewer than 3 moving vehicles: road axis assumed horizontal.")
        axis = np.array([1.0, 0.0])
    else:
        V = np.array(vecs)
        w, e = np.linalg.eigh(V.T @ V)
        axis = e[:, -1]
    if axis[0] < 0:
        axis = -axis
    normal = np.array([-axis[1], axis[0]])
    ang = np.degrees(np.arctan2(axis[1], axis[0]))
    if 20 < abs(ang) % 90 < 70:
        warnings.append(f"Road axis is {ang:.0f} deg from the image axes; car length "
                        "from axis-aligned boxes is overestimated, so speeds are low.")

    if m_per_px is None:
        m_per_px, car_px = estimate_scale(det, ang)
        scale_src = f"median car = {car_px:.0f} px taken as {CAR_LENGTH_M} m"
    else:
        scale_src = "given by user"

    s = rx * axis[0] + ry * axis[1]               # along-road, px
    l = rx * normal[0] + ry * normal[1]           # lateral, px

    # --- per-track direction: sign of along-road displacement
    raw = {}
    for t in np.unique(tids):
        m = np.where(tids == t)[0]
        if len(m) < fps * min_seconds:
            continue
        order = m[np.argsort(frames[m])]
        raw[t] = order
    moving_lat = {+1: [], -1: []}
    track_dir = {}
    for t, idx in raw.items():
        ds = (s[idx][-1] - s[idx][0]) * m_per_px
        if abs(ds) > 3.0:
            track_dir[t] = int(np.sign(ds))
            moving_lat[track_dir[t]].append(np.median(l[idx]))
    # A direction is real only if enough vehicles move along it. Otherwise its
    # "movers" are jitter/ID swaps in a slow queue: fold them into the main one.
    n_mov = {d: len(v) for d, v in moving_lat.items()}
    main = max(n_mov, key=n_mov.get)
    other = -main
    if n_mov[other] < max(3, 0.1 * n_mov[main]):
        for t in [t for t, d in track_dir.items() if d == other]:
            del track_dir[t]
        moving_lat[other] = []
    # stopped vehicles join the direction whose lanes they sit next to
    lat_c = {d: np.median(v) for d, v in moving_lat.items() if v}
    for t, idx in raw.items():
        if t not in track_dir:
            if not lat_c:
                track_dir[t] = +1
            else:
                lm = np.median(l[idx])
                track_dir[t] = min(lat_c, key=lambda d: abs(lat_c[d] - lm))

    # --- build cleaned trajectories
    win = max(5, int(round(fps * 0.6)) | 1)       # ~0.6 s Savitzky-Golay window
    trajs = []
    n_split = 0
    for t, idx in raw.items():
        d = track_dir[t]
        tt = frames[idx] / fps
        xx = d * s[idx] * m_per_px
        yy = d * l[idx] * m_per_px
        # split at jumps (ID switch or missed frames with teleport)
        gaps = np.where((np.diff(tt) > 0.5) |
                        (np.abs(np.diff(xx)) / np.maximum(np.diff(tt), 1e-6) > MAX_SPEED_MS))[0]
        n_split += len(gaps)
        for seg in np.split(np.arange(len(tt)), gaps + 1):
            if len(seg) < max(win, fps * min_seconds):
                continue
            ts, xs, ys = tt[seg], xx[seg], yy[seg]
            xs_s = savgol_filter(xs, win, 2)
            ys_s = savgol_filter(ys, win, 2)
            v = savgol_filter(xs, win, 2, deriv=1, delta=1.0 / fps)
            v = np.clip(v, 0, MAX_SPEED_MS)        # no reversing on a freeway
            trajs.append({"id": int(t), "dir": d, "t": ts, "x": xs_s, "y": ys_s, "v": v})

    # --- camera footprint along the road for each frame and direction
    F = cam.shape[0]
    cx = np.array([mx, W - mx, W - mx, mx])
    cy = np.array([my, my, H - my, H - my])
    fp = {}
    for d in (+1, -1):
        lo = np.empty(F)
        hi = np.empty(F)
        for f in range(F):
            px, py = _to_ref(np.repeat(cam[f][None], 4, 0), cx, cy)
            sx = d * (px * axis[0] + py * axis[1]) * m_per_px
            lo[f], hi[f] = sx.min(), sx.max()
        fp[d] = np.stack([lo, hi], 1)

    # shift x so each direction starts at 0 m (most upstream point seen)
    for d in (+1, -1):
        x0 = fp[d][:, 0].min()
        fp[d] -= x0
        for tr in trajs:
            if tr["dir"] == d:
                tr["x"] = tr["x"] - x0

    cam_ok = trk["cam_ok"]
    bad = 1 - cam_ok.mean()
    if bad > 0.05:
        warnings.append(f"Camera motion fit was weak on {bad:.0%} of frames; positions "
                        "there are extrapolated and may drift.")
    if n_split > 0.3 * max(len(raw), 1):
        warnings.append(f"{n_split} track breaks (ID switches or jumps) for {len(raw)} "
                        "tracks; flow counts may be inflated.")

    meta = {
        "fps": fps, "m_per_px": m_per_px, "scale_source": scale_src,
        "axis_deg": float(ang), "n_frames": F, "duration_s": F / fps,
        "n_tracks": len(raw), "n_segments": len(trajs),
        "camera_fit_ok_frac": float(cam_ok.mean()), "warnings": warnings,
    }
    return {"trajectories": trajs, "footprint": fp, "meta": meta}
