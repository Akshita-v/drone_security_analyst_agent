"""Vision tracking placeholder for DroneGuard."""
from dataclasses import dataclass, field
import math
from typing import Any
import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    class_name: str
    class_id: int
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)


@dataclass
class Track:
    track_id: int
    class_name: str
    first_seen_sec: float
    last_seen_sec: float
    last_bbox: tuple[float, float, float, float]
    observations: list[dict[str, Any]] = field(default_factory=list)

    @property
    def duration_sec(self) -> float:
        return round(max(0.0, self.last_seen_sec - self.first_seen_sec), 3)

    @property
    def total_displacement_px(self) -> float:
        if len(self.observations) < 2:
            return 0.0
        dist = 0.0
        for i in range(1, len(self.observations)):
            x1, y1 = self.observations[i - 1]["center"]
            x2, y2 = self.observations[i]["center"]
            dist += math.hypot(x2 - x1, y2 - y1)
        return round(dist, 2)


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


class VisionTracker:
    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        imgsz: int = 1280,
        conf_threshold: float = 0.10,
        iou_threshold: float = 0.45,
        target_classes: tuple[str, ...] = ("person", "bicycle", "kite", "car", "motorcycle", "bus", "truck"),
        track_iou_threshold: float = 0.20,
        max_bridged_gap_sec: float = 15.0,
        class_conf_thresholds: dict[str, float] | None = None,
    ) -> None:
        self.model = YOLO(model_name)
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.target_classes = set(target_classes)
        self.class_conf_thresholds = dict(class_conf_thresholds or {})
        self.track_iou_threshold = track_iou_threshold
        self.max_bridged_gap_sec = max_bridged_gap_sec
        self._next_track_id = 1
        self.tracks: dict[int, Track] = {}

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        detections: list[Detection] = []
        height, width = frame_bgr.shape[:2]
        tiles = self._inference_tiles(frame_bgr)
        for tile, offset_x, offset_y in tiles:
            results = self.model.predict(
                source=tile,
                imgsz=self.imgsz,
                conf=min(0.05, self.conf_threshold),
                iou=self.iou_threshold,
                verbose=False,
            )
            if not results:
                continue

            res = results[0]
            names = res.names or {}
            boxes = res.boxes
            if boxes is None:
                continue

            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy()

            for box, conf, cls_idx in zip(xyxy_arr, conf_arr, cls_arr):
                cid = int(cls_idx)
                cname = str(names.get(cid, cid))
                if self.target_classes and cname not in self.target_classes:
                    continue
                detections.append(
                    Detection(
                        class_name=cname,
                        class_id=cid,
                        confidence=round(float(conf), 4),
                        bbox=(
                            float(box[0]) + offset_x,
                            float(box[1]) + offset_y,
                            float(box[2]) + offset_x,
                            float(box[3]) + offset_y,
                        ),
                    )
                )
        accepted = []
        low_confidence_people = []
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            box_width = max(0.0, x2 - x1)
            box_height = max(0.0, y2 - y1)
            min_confidence = max(
                self.conf_threshold,
                self.class_conf_thresholds.get(detection.class_name, self.conf_threshold),
            )
            if detection.class_name == "person" and detection.confidence < min_confidence:
                if (
                    box_width <= frame_bgr.shape[1] * 0.2
                    and box_height <= frame_bgr.shape[0] * 0.25
                ):
                    low_confidence_people.append(detection)
            elif detection.confidence >= min_confidence:
                accepted.append(detection)

        two_wheelers = [d for d in accepted if d.class_name in {"bicycle", "motorcycle"}]
        for person in low_confidence_people:
            if any(self._overlap_of_smaller(person.bbox, bike.bbox) >= 0.5 for bike in two_wheelers):
                accepted.append(person)
        return self._remove_tile_duplicates(accepted)

    @staticmethod
    def _inference_tiles(frame_bgr: np.ndarray) -> list[tuple[np.ndarray, int, int]]:
        height, width = frame_bgr.shape[:2]
        tile_width = min(1536, width)
        tile_height = min(1296, height)
        if width <= tile_width and height <= tile_height:
            return [(frame_bgr, 0, 0)]

        x_starts = list(range(0, max(1, width - tile_width + 1), max(1, int(tile_width * 0.75))))
        y_starts = list(range(0, max(1, height - tile_height + 1), max(1, int(tile_height * 0.75))))
        x_starts.append(max(0, width - tile_width))
        y_starts.append(max(0, height - tile_height))
        tiles: list[tuple[np.ndarray, int, int]] = []
        for y in sorted(set(y_starts)):
            for x in sorted(set(x_starts)):
                tiles.append((frame_bgr[y:y + tile_height, x:x + tile_width], x, y))
        return tiles

    @staticmethod
    def _remove_tile_duplicates(detections: list[Detection]) -> list[Detection]:
        retained: list[Detection] = []
        for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
            x1, y1, x2, y2 = detection.bbox
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            duplicate = False
            for existing in retained:
                if existing.class_name != detection.class_name:
                    continue
                iou = compute_iou(existing.bbox, detection.bbox)
                ex1, ey1, ex2, ey2 = existing.bbox
                intersection = (
                    max(0.0, min(x2, ex2) - max(x1, ex1))
                    * max(0.0, min(y2, ey2) - max(y1, ey1))
                )
                existing_area = max(0.0, ex2 - ex1) * max(0.0, ey2 - ey1)
                overlap_of_smaller = intersection / min(area, existing_area) if min(area, existing_area) else 0.0
                if iou >= 0.5 or overlap_of_smaller >= 0.85:
                    duplicate = True
                    break
            if not duplicate:
                retained.append(detection)
        associated_bicycles = [
            bicycle for bicycle in retained
            if bicycle.class_name == "bicycle"
            and any(
                person.class_name == "person"
                and VisionTracker._overlap_of_smaller(person.bbox, bicycle.bbox) >= 0.5
                for person in retained
            )
        ]
        return [
            detection for detection in retained
            if not (
                detection.class_name == "motorcycle"
                and any(
                    VisionTracker._overlap_of_smaller(detection.bbox, bicycle.bbox) >= 0.85
                    for bicycle in associated_bicycles
                )
            )
        ]

    @staticmethod
    def _overlap_of_smaller(
        box_a: tuple[float, float, float, float],
        box_b: tuple[float, float, float, float],
    ) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        smaller_area = min(area_a, area_b)
        return intersection / smaller_area if smaller_area else 0.0

    def update(self, frame_index: int, timestamp_sec: float, detections: list[Detection]) -> list[tuple[Detection, int]]:
        matched_pairs: list[tuple[Detection, int]] = []
        used_track_ids: set[int] = set()

        # Expire stale tracks exceeding max_bridged_gap_sec
        stale_ids = [
            tid for tid, tr in self.tracks.items()
            if (timestamp_sec - tr.last_seen_sec) > self.max_bridged_gap_sec
        ]
        for tid in stale_ids:
            del self.tracks[tid]

        for det in detections:
            best_tid: int | None = None
            best_match_score = float("-inf")

            for tid, tr in self.tracks.items():
                if tid in used_track_ids or tr.class_name != det.class_name:
                    continue
                score = compute_iou(tr.last_bbox, det.bbox)
                tx1, ty1, tx2, ty2 = tr.last_bbox
                distance = math.hypot(det.center[0] - (tx1 + tx2) / 2, det.center[1] - (ty1 + ty2) / 2)
                diagonal = math.hypot(tx2 - tx1, ty2 - ty1)
                max_center_distance = max(180.0, min(300.0, diagonal * 2.0))
                if score >= self.track_iou_threshold:
                    match_score = 2.0 + score
                elif distance <= max_center_distance:
                    match_score = 1.0 - distance / max_center_distance
                else:
                    continue
                if match_score > best_match_score:
                    best_match_score = match_score
                    best_tid = tid

            if best_tid is not None:
                tr = self.tracks[best_tid]
                used_track_ids.add(best_tid)
                tr.last_seen_sec = timestamp_sec
                tr.last_bbox = det.bbox
                tr.observations.append({
                    "frame_index": frame_index,
                    "timestamp_sec": timestamp_sec,
                    "bbox": det.bbox,
                    "center": det.center,
                    "bottom_center": det.bottom_center,
                    "confidence": det.confidence,
                })
                matched_pairs.append((det, best_tid))
            else:
                new_tid = self._next_track_id
                self._next_track_id += 1
                tr = Track(
                    track_id=new_tid,
                    class_name=det.class_name,
                    first_seen_sec=timestamp_sec,
                    last_seen_sec=timestamp_sec,
                    last_bbox=det.bbox,
                    observations=[{
                        "frame_index": frame_index,
                        "timestamp_sec": timestamp_sec,
                        "bbox": det.bbox,
                        "center": det.center,
                        "bottom_center": det.bottom_center,
                        "confidence": det.confidence,
                    }],
                )
                self.tracks[new_tid] = tr
                used_track_ids.add(new_tid)
                matched_pairs.append((det, new_tid))

        return matched_pairs