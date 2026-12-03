"""
Vehicle Detection & Tracking for TITAN data pipeline.

Uses YOLO26-OBB for oriented bounding box detection on thermal drone
footage with BoT-SORT for persistent multi-object tracking.

Design choices (verified):
  - YOLO26-OBB: +2.5-3.4 mAP over YOLO11-OBB, aspect-ratio-aware angle
    loss, pretrained on DOTAv1 aerial imagery (arXiv:2606.03748)
  - BoT-SORT: camera motion compensation (sparseOptFlow) yields 35% fewer
    ID switches than ByteTrack on drone footage (arXiv:2206.14651)
  - Thermal preprocessing: 1-ch → 3-ch mapping + CLAHE, no color jitter
    (validated by WACV 2026 RTIOD challenge winners)
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO


def preprocess_thermal_frame(frame):
    """Prepare a thermal frame for YOLO inference.

    1. Convert to single-channel grayscale
    2. Apply CLAHE for local contrast enhancement
    3. Map to 3-channel (required by COCO-pretrained backbones)

    The 3-channel mapping is validated by WACV 2026 RTIOD challenge:
    top teams mapped 1-ch thermal to 3-ch to exploit pretrained weights.
    """
    if len(frame.shape) == 3 and frame.shape[2] == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    elif len(frame.shape) == 3 and frame.shape[2] == 1:
        gray = frame[:, :, 0]
    else:
        gray = frame

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 1-ch → 3-ch: stack identical channels (preserves thermal intensity)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def run_tracking(video_path, model_path="yolo26n-obb.pt",
                 tracker="botsort.yaml", conf=0.25, iou=0.5,
                 imgsz=640, thermal_preprocess=True,
                 device=None, verbose=False):
    """Run YOLO26-OBB detection + BoT-SORT tracking on a thermal video.

    Args:
        video_path: path to thermal video (.MP4)
        model_path: YOLO weights. Options:
            - 'yolo26n-obb.pt': nano OBB (fast, DOTAv1 pretrained)
            - 'yolo26s-obb.pt': small OBB (better accuracy)
            - 'yolo26n.pt': nano standard detection (if OBB labels unavailable)
            - path to custom fine-tuned weights
        tracker: 'botsort.yaml' (recommended for drone) or 'bytetrack.yaml'
        conf: detection confidence threshold
        iou: IoU threshold for NMS
        imgsz: inference image size (640 default, 1280 for small objects)
        thermal_preprocess: apply CLAHE + 3-ch mapping
        device: 'cuda', 'cpu', or None (auto-detect)
        verbose: print per-video progress
    Returns:
        tracks: list of dicts, one per frame (see _parse_result)
        video_info: dict with fps, width, height, total_frames
    """
    video_path = str(video_path)
    model = YOLO(model_path)
    is_obb = '-obb' in model_path or model.task == 'obb'

    # Get video metadata
    cap = cv2.VideoCapture(video_path)
    video_info = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'is_obb': is_obb,
    }
    cap.release()

    if verbose:
        det_type = "OBB" if is_obb else "AABB"
        print(f"[{det_type}] {Path(video_path).name}: "
              f"{video_info['width']}x{video_info['height']} @ "
              f"{video_info['fps']:.0f}fps, {video_info['total_frames']} frames")

    # Frame-by-frame processing (required for thermal preprocessing)
    # Also needed because BoT-SORT's GMC (camera motion compensation)
    # works best with persist=True on sequential frames
    cap = cv2.VideoCapture(video_path)
    tracks = []
    frame_idx = 0

    # Determine class filter based on model type
    # Custom fine-tuned models: class 0 = vehicle → no filter needed
    # COCO pretrained: 0=person, 2=car, 3=motorcycle, 5=bus, 7=truck
    # Check number of classes to decide
    num_classes = len(model.names)
    if num_classes <= 5:
        # Custom fine-tuned model (few classes) — accept all
        class_filter = None
    elif not is_obb:
        # COCO pretrained standard model — filter to vehicles only
        class_filter = [2, 3, 5, 7]
    else:
        # OBB pretrained on DOTAv1 — accept all
        class_filter = None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if thermal_preprocess:
            frame = preprocess_thermal_frame(frame)

        results = model.track(
            source=frame,
            tracker=tracker,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=device,
            persist=True,
            verbose=False,
            classes=class_filter,
        )

        if results and len(results) > 0:
            track_data = _parse_result(results[0], frame_idx, is_obb)
        else:
            track_data = _empty_frame(frame_idx)

        tracks.append(track_data)
        frame_idx += 1

        if verbose and frame_idx % 250 == 0:
            print(f"  frame {frame_idx}/{video_info['total_frames']}")

    cap.release()

    if verbose:
        total_dets = sum(len(t['track_ids']) for t in tracks)
        unique_ids = set()
        for t in tracks:
            unique_ids.update(t['track_ids'].tolist())
        print(f"  Done: {total_dets} detections, {len(unique_ids)} unique tracks")

    return tracks, video_info


def _parse_result(result, frame_idx, is_obb=False):
    """Parse a single ultralytics result into our track format.

    Returns dict with:
        frame_idx: int
        track_ids: (N,) int — persistent IDs from BoT-SORT
        centroids: (N, 2) — center x, y in pixels
        bboxes: (N, 4) — x1, y1, x2, y2 (axis-aligned enclosing box)
        areas: (N,) — bounding box area in pixels
        confidences: (N,) — detection confidence
        angles: (N,) — OBB rotation angle in radians (0 if standard detection)
        widths: (N,) — bbox width
        heights: (N,) — bbox height
    """
    # Handle case where tracker hasn't assigned IDs yet
    # (happens with sparse/low-conf detections — fallback to frame-level detection)
    has_tracking = False

    if is_obb and hasattr(result, 'obb') and result.obb is not None:
        obb = result.obb
        if obb is None or len(obb) == 0:
            return _empty_frame(frame_idx)

        if obb.id is not None:
            track_ids = obb.id.cpu().numpy().astype(int)
            has_tracking = True
        else:
            # No track IDs assigned yet — use detection index as temporary ID
            track_ids = np.arange(len(obb))
        confs = obb.conf.cpu().numpy()

        # OBB gives us xywhr (center_x, center_y, width, height, rotation)
        xywhr = obb.xywhr.cpu().numpy()  # (N, 5)
        centroids = xywhr[:, :2]
        widths = xywhr[:, 2]
        heights = xywhr[:, 3]
        angles = xywhr[:, 4]  # radians

        # Compute axis-aligned enclosing box from OBB for compatibility
        xyxy = obb.xyxy.cpu().numpy() if hasattr(obb, 'xyxy') else _obb_to_xyxy(xywhr)
        areas = widths * heights

    else:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return _empty_frame(frame_idx)

        if boxes.id is not None:
            track_ids = boxes.id.cpu().numpy().astype(int)
            has_tracking = True
        else:
            track_ids = np.arange(len(boxes))
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()

        centroids = np.column_stack([
            (xyxy[:, 0] + xyxy[:, 2]) / 2,
            (xyxy[:, 1] + xyxy[:, 3]) / 2,
        ])
        widths = xyxy[:, 2] - xyxy[:, 0]
        heights = xyxy[:, 3] - xyxy[:, 1]
        areas = widths * heights
        angles = np.zeros(len(track_ids))  # no rotation info from standard detection

    return {
        'frame_idx': frame_idx,
        'track_ids': track_ids,
        'centroids': centroids,
        'bboxes': xyxy,
        'areas': areas,
        'confidences': confs,
        'angles': angles,
        'widths': widths,
        'heights': heights,
    }


def _obb_to_xyxy(xywhr):
    """Convert oriented bounding boxes to axis-aligned enclosing boxes."""
    cx, cy, w, h, angle = xywhr[:, 0], xywhr[:, 1], xywhr[:, 2], xywhr[:, 3], xywhr[:, 4]
    cos_a = np.abs(np.cos(angle))
    sin_a = np.abs(np.sin(angle))
    # Axis-aligned enclosing box dimensions
    aa_w = w * cos_a + h * sin_a
    aa_h = w * sin_a + h * cos_a
    return np.column_stack([
        cx - aa_w / 2, cy - aa_h / 2,
        cx + aa_w / 2, cy + aa_h / 2,
    ])


def _empty_frame(frame_idx):
    """Return empty track data for a frame with no detections."""
    return {
        'frame_idx': frame_idx,
        'track_ids': np.array([], dtype=int),
        'centroids': np.zeros((0, 2)),
        'bboxes': np.zeros((0, 4)),
        'areas': np.array([]),
        'confidences': np.array([]),
        'angles': np.array([]),
        'widths': np.array([]),
        'heights': np.array([]),
    }
