"""Detection + tracking (one pass), then camera motion estimation (second pass).

The drone is not fixed: it drifts and pans along the road. Vehicle pixel
positions therefore mix vehicle motion with camera motion. We estimate the
camera motion from the BACKGROUND only (vehicle boxes are masked out) and
express every detection in the pixel frame of the first video frame.

Output per video (cached as .npz):
  det:  (N, 8) float  [frame, track_id, cx, cy, w, h, conf, 0]
  cam:  (F, 3, 3)     homogeneous transform: current frame px -> reference px
  cam_ok: (F,) bool   False where the background fit was weak (fallback used)
  fps, width, height
"""

from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from data.detector import preprocess_thermal_frame


def _background_motion(prev_gray, cur_gray, prev_boxes, width, height):
    """Camera translation mapping current -> previous frame, from background only.

    The drone flies at fixed height with a stabilised gimbal, so frame-to-frame
    motion is a translation. Fitting rotation/scale as well lets small errors
    compound over thousands of frames (we saw 0.37x scale, 156 deg rotation).
    Features are taken only outside (dilated) vehicle boxes; the translation is
    the median feature shift, refined on the features that agree with it.
    Returns (3x3 matrix or None, n_inliers).
    """
    mask = np.full((height, width), 255, np.uint8)
    for x1, y1, x2, y2 in prev_boxes:
        cv2.rectangle(mask, (int(x1) - 15, int(y1) - 15), (int(x2) + 15, int(y2) + 15), 0, -1)

    pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=600, qualityLevel=0.005,
                                  minDistance=6, mask=mask)
    if pts is None or len(pts) < 12:
        return None, 0
    nxt, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, pts, None,
                                            winSize=(21, 21), maxLevel=3)
    good = st.ravel() == 1
    if good.sum() < 12:
        return None, int(good.sum())
    shift = (pts[good] - nxt[good]).reshape(-1, 2)     # current -> previous
    med = np.median(shift, axis=0)
    inl = np.linalg.norm(shift - med, axis=1) < 1.0
    if inl.sum() < 12 or inl.mean() < 0.3:
        return None, int(inl.sum())
    t = shift[inl].mean(axis=0)
    return np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]], float), int(inl.sum())


def estimate_camera(video_path, det, cache_dir, force=False):
    """Camera transforms (current px -> first-frame px) for every frame. Cached."""
    cache = Path(cache_dir) / "camera.npz"
    if cache.exists() and not force:
        z = np.load(cache)
        return z["cam"], z["cam_ok"]
    cap = cv2.VideoCapture(str(video_path))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = det[:, 0].astype(int)
    T_ref, last = np.eye(3), np.eye(3)
    cams, oks, prev_gray, fi = [], [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(preprocess_thermal_frame(frame), cv2.COLOR_BGR2GRAY)
        if prev_gray is None:
            oks.append(True)
        else:
            boxes = det[frames == fi - 1]
            xyxy = np.stack([boxes[:, 2] - boxes[:, 4] / 2, boxes[:, 3] - boxes[:, 5] / 2,
                             boxes[:, 2] + boxes[:, 4] / 2, boxes[:, 3] + boxes[:, 5] / 2], 1)
            step, _ = _background_motion(prev_gray, gray, xyxy, W, H)
            if step is None:
                step = last
                oks.append(False)
            else:
                last = step
                oks.append(True)
            T_ref = T_ref @ step
        cams.append(T_ref.copy())
        prev_gray = gray
        fi += 1
    cap.release()
    cam, cam_ok = np.array(cams), np.array(oks, bool)
    np.savez_compressed(cache, cam=cam, cam_ok=cam_ok)
    return cam, cam_ok


def extract_tracks(video_path, detector_path, cache_dir, device=None,
                   conf=0.25, iou=0.5, imgsz=640, tracker="botsort.yaml",
                   force=False, verbose=True):
    """Run the trained detector + BoT-SORT, and estimate camera motion.

    Results are cached in cache_dir/tracks.npz; set force=True to recompute.
    """
    cache = Path(cache_dir) / "tracks.npz"
    if cache.exists() and not force:
        z = np.load(cache)
        out = {k: z[k] for k in z.files if k not in ("cam", "cam_ok")}
        out["cam"], out["cam_ok"] = estimate_camera(video_path, out["det"], cache_dir, force)
        return out

    model = YOLO(str(detector_path))
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    rows = []
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        proc = preprocess_thermal_frame(frame)

        res = model.track(source=proc, tracker=tracker, conf=conf, iou=iou,
                          imgsz=imgsz, device=device, persist=True, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            cf = res.boxes.conf.cpu().numpy()
            ids = (res.boxes.id.cpu().numpy().astype(int)
                   if res.boxes.id is not None else np.full(len(xyxy), -1))
            for (x1, y1, x2, y2), c, tid in zip(xyxy, cf, ids):
                rows.append([fi, tid, (x1 + x2) / 2, (y1 + y2) / 2,
                             x2 - x1, y2 - y1, c, 0])

        fi += 1
        if verbose and fi % 500 == 0:
            print(f"    frame {fi}/{n_total}")
    cap.release()

    out = {
        "det": np.array(rows, dtype=np.float64).reshape(-1, 8),
        "fps": np.array(fps),
        "width": np.array(W),
        "height": np.array(H),
    }
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    out["cam"], out["cam_ok"] = estimate_camera(video_path, out["det"], cache_dir, True)
    return out
