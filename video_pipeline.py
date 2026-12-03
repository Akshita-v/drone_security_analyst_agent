"""Video processing pipeline placeholder for DroneGuard."""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np


@dataclass
class SampledFrame:
    frame_index: int
    timestamp_sec: float
    frame_bgr: np.ndarray
    motion_score: float
    has_motion: bool


def inspect_video_metadata(video_path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = (total_frames / fps) if fps > 0 and total_frames > 0 else 0.0
        return {
            "width": width,
            "height": height,
            "fps": fps,
            "total_frames": total_frames,
            "duration_sec": round(duration_sec, 3),
        }
    finally:
        cap.release()


def _is_valid_frame(frame: np.ndarray | None) -> bool:
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return False
    if frame.ndim != 3 or frame.shape[2] != 3:
        return False
    if frame.shape[0] <= 0 or frame.shape[1] <= 0:
        return False
    return True


def _compute_motion_pct(
    prev_gray: np.ndarray | None,
    curr_gray: np.ndarray,
    blur_kernel: int,
    pixel_diff_thresh: int = 25,
) -> float:
    if prev_gray is None:
        return 100.0
    k = blur_kernel if blur_kernel % 2 == 1 and blur_kernel >= 3 else 5
    a = cv2.GaussianBlur(prev_gray, (k, k), 0)
    b = cv2.GaussianBlur(curr_gray, (k, k), 0)
    diff = cv2.absdiff(a, b)
    changed = (diff > pixel_diff_thresh).astype(np.float32)
    return float(changed.mean() * 100.0)


def iter_sampled_frames(
    video_path: str | Path,
    target_fps: float = 1.0,
    max_frames: int = 400,
    motion_threshold: float = 1.5,
    blur_kernel: int = 5,
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if source_fps <= 0:
        source_fps = 30.0
    effective_target_fps = max(0.1, float(target_fps))
    stride = max(1, int(round(source_fps / effective_target_fps)))

    raw_idx = 0
    sampled_count = 0
    prev_gray: np.ndarray | None = None

    try:
        while sampled_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if raw_idx % stride == 0:
                if not _is_valid_frame(frame):
                    raw_idx += 1
                    continue

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                motion_pct = _compute_motion_pct(prev_gray, gray, blur_kernel=blur_kernel)
                prev_gray = gray

                ts_sec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
                if ts_sec <= 0.0 and raw_idx > 0:
                    ts_sec = raw_idx / source_fps

                has_motion = motion_pct >= motion_threshold
                sampled_count += 1
                yield SampledFrame(
                    frame_index=raw_idx,
                    timestamp_sec=round(ts_sec, 3),
                    frame_bgr=frame,
                    motion_score=round(motion_pct, 3),
                    has_motion=has_motion,
                )

            raw_idx += 1
    finally:
        cap.release()