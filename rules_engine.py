"""Rules engine placeholder for DroneGuard."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import cv2
import numpy as np

from vision_tracker import Detection, Track

VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}


@dataclass
class SecurityEvent:
    event_id: str
    rule_id: str
    event_type: str
    severity: str
    timestamp_sec: float
    frame_index: int
    track_id: int | None
    zone_name: str
    reason: str
    telemetry_status: str
    telemetry_summary: dict[str, Any] | None
    evidence_path: str | None = None
    evidence_clip_path: str | None = None
    caption: str = ""


def point_in_polygon(point: tuple[float, float], polygon: list[tuple[int, int]]) -> bool:
    if not polygon or len(polygon) < 3:
        return False
    pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
    res = cv2.pointPolygonTest(pts, (float(point[0]), float(point[1])), False)
    return res >= 0


class RulesEngine:
    def __init__(
        self,
        restricted_zone: list[tuple[int, int]],
        main_gate_zone: list[tuple[int, int]],
        loiter_min_sec: float = 45.0,
        loiter_min_obs: int = 4,
        stopped_vehicle_min_sec: float = 20.0,
        stopped_vehicle_max_disp_px: float = 15.0,
        multi_person_min_sec: float = 20.0,
        repeated_entry_min_count: int = 2,
        save_evidence_frames: bool = True,
    ) -> None:
        self.restricted_zone = restricted_zone
        self.main_gate_zone = main_gate_zone
        self.loiter_min_sec = loiter_min_sec
        self.loiter_min_obs = loiter_min_obs
        self.stopped_vehicle_min_sec = stopped_vehicle_min_sec
        self.stopped_vehicle_max_disp_px = stopped_vehicle_max_disp_px
        self.multi_person_min_sec = multi_person_min_sec
        self.repeated_entry_min_count = repeated_entry_min_count
        self.save_evidence_frames = save_evidence_frames

        self._event_counter = 0
        self._track_zone_state: dict[int, str] = {}
        self._track_entry_count: dict[int, int] = {}
        self._track_had_exit: dict[int, bool] = {}
        self._emitted_keys: set[tuple[Any, ...]] = set()
        self._person_first_multi_sec: float | None = None

    def _next_event_id(self) -> str:
        self._event_counter += 1
        return f"EVT-{self._event_counter:04d}"

    def _classify_zone(self, pt: tuple[float, float]) -> str:
        if point_in_polygon(pt, self.restricted_zone):
            return "RESTRICTED_ZONE"
        if point_in_polygon(pt, self.main_gate_zone):
            return "MAIN_GATE"
        return "OUTSIDE"

    def save_evidence(self, frame_bgr: np.ndarray, event_id: str, evidence_dir: Path) -> str | None:
        if not self.save_evidence_frames or frame_bgr is None or frame_bgr.size == 0:
            return None
        evidence_dir.mkdir(parents=True, exist_ok=True)
        out_path = evidence_dir / f"{event_id}.jpg"
        if not cv2.imwrite(str(out_path), frame_bgr):
            raise OSError(f"Unable to write evidence snapshot: {out_path}")
        return str(out_path)

    def evaluate(
        self,
        frame_index: int,
        timestamp_sec: float,
        frame_bgr: np.ndarray,
        matched_pairs: list[tuple[Detection, int]],
        active_tracks: dict[int, Track],
        telemetry_match: dict[str, Any],
        evidence_dir: Path,
    ) -> list[SecurityEvent]:
        events: list[SecurityEvent] = []
        t_status = telemetry_match.get("status", "NO_TELEMETRY")
        t_rec = telemetry_match.get("record")

        for det, tid in matched_pairs:
            tr = active_tracks.get(tid)
            if tr is None:
                continue

            if det.class_name == "person" and len(tr.observations) == 1:
                detection_key = ("D-001", tid)
                if detection_key not in self._emitted_keys:
                    self._emitted_keys.add(detection_key)
                    eid = self._next_event_id()
                    ev_path = self.save_evidence(frame_bgr, eid, evidence_dir)
                    events.append(
                        SecurityEvent(
                            event_id=eid,
                            rule_id="D-001",
                            event_type="person_detected",
                            severity="INFO",
                            timestamp_sec=timestamp_sec,
                            frame_index=frame_index,
                            track_id=tid,
                            zone_name=self._classify_zone(det.bottom_center),
                            reason=(
                                f"Person Track {tid} detected with {det.confidence:.0%} confidence. "
                                "This is an informational detection, not a suspicious-activity finding."
                            ),
                            telemetry_status=t_status,
                            telemetry_summary=t_rec,
                            evidence_path=ev_path,
                        )
                    )

            zone = self._classify_zone(det.bottom_center)
            prev_zone = self._track_zone_state.get(tid, "OUTSIDE")
            self._track_zone_state[tid] = zone

            if prev_zone != "RESTRICTED_ZONE" and zone == "RESTRICTED_ZONE":
                self._track_entry_count[tid] = self._track_entry_count.get(tid, 0) + 1
                key = ("R-002", tid, self._track_entry_count[tid])
                if key not in self._emitted_keys:
                    self._emitted_keys.add(key)
                    eid = self._next_event_id()
                    ev_path = self.save_evidence(frame_bgr, eid, evidence_dir)
                    events.append(
                        SecurityEvent(
                            event_id=eid,
                            rule_id="R-002",
                            event_type="restricted_zone_entry",
                            severity="HIGH",
                            timestamp_sec=timestamp_sec,
                            frame_index=frame_index,
                            track_id=tid,
                            zone_name=zone,
                            reason=f"Track {tid} ({det.class_name}) transitioned from {prev_zone} to {zone}.",
                            telemetry_status=t_status,
                            telemetry_summary=t_rec,
                            evidence_path=ev_path,
                        )
                    )

                if (
                    self._track_entry_count[tid] >= self.repeated_entry_min_count
                    and self._track_had_exit.get(tid, False)
                ):
                    r_key = ("R-003", tid)
                    if r_key not in self._emitted_keys:
                        self._emitted_keys.add(r_key)
                        eid = self._next_event_id()
                        ev_path = self.save_evidence(frame_bgr, eid, evidence_dir)
                        events.append(
                            SecurityEvent(
                                event_id=eid,
                                rule_id="R-003",
                                event_type="repeated_entry",
                                severity="HIGH",
                                timestamp_sec=timestamp_sec,
                                frame_index=frame_index,
                                track_id=tid,
                                zone_name=zone,
                                reason=f"Track {tid} re-entered restricted zone ({self._track_entry_count[tid]} entries after exit).",
                                telemetry_status=t_status,
                                telemetry_summary=t_rec,
                                evidence_path=ev_path,
                            )
                        )

            elif prev_zone == "RESTRICTED_ZONE" and zone != "RESTRICTED_ZONE":
                self._track_had_exit[tid] = True

            # Loitering check (person in main gate or restricted zone)
            if (
                det.class_name == "person"
                and zone in ("MAIN_GATE", "RESTRICTED_ZONE")
                and len(tr.observations) >= self.loiter_min_obs
                and tr.duration_sec >= self.loiter_min_sec
            ):
                l_key = ("R-001", tid)
                if l_key not in self._emitted_keys:
                    self._emitted_keys.add(l_key)
                    eid = self._next_event_id()
                    ev_path = self.save_evidence(frame_bgr, eid, evidence_dir)
                    events.append(
                        SecurityEvent(
                            event_id=eid,
                            rule_id="R-001",
                            event_type="loitering",
                            severity="MEDIUM",
                            timestamp_sec=timestamp_sec,
                            frame_index=frame_index,
                            track_id=tid,
                            zone_name=zone,
                            reason=f"Person Track {tid} remained in {zone} for {tr.duration_sec}s across {len(tr.observations)} observations.",
                            telemetry_status=t_status,
                            telemetry_summary=t_rec,
                            evidence_path=ev_path,
                        )
                    )

            # Stopped vehicle check
            if (
                det.class_name in VEHICLE_CLASSES
                and tr.duration_sec >= self.stopped_vehicle_min_sec
                and tr.total_displacement_px <= self.stopped_vehicle_max_disp_px
            ):
                v_key = ("R-004", tid)
                if v_key not in self._emitted_keys:
                    self._emitted_keys.add(v_key)
                    eid = self._next_event_id()
                    ev_path = self.save_evidence(frame_bgr, eid, evidence_dir)
                    events.append(
                        SecurityEvent(
                            event_id=eid,
                            rule_id="R-004",
                            event_type="vehicle_stopped",
                            severity="MEDIUM",
                            timestamp_sec=timestamp_sec,
                            frame_index=frame_index,
                            track_id=tid,
                            zone_name=zone,
                            reason=f"Vehicle Track {tid} ({det.class_name}) moved {tr.total_displacement_px}px over {tr.duration_sec}s.",
                            telemetry_status=t_status,
                            telemetry_summary=t_rec,
                            evidence_path=ev_path,
                        )
                    )

        # Multiple persons present concurrently
        active_persons = [tr for tr in active_tracks.values() if tr.class_name == "person"]
        if len(active_persons) >= 2:
            if self._person_first_multi_sec is None:
                self._person_first_multi_sec = timestamp_sec
            elif (timestamp_sec - self._person_first_multi_sec) >= self.multi_person_min_sec:
                m_key = ("R-005", int(self._person_first_multi_sec))
                if m_key not in self._emitted_keys:
                    self._emitted_keys.add(m_key)
                    eid = self._next_event_id()
                    ev_path = self.save_evidence(frame_bgr, eid, evidence_dir)
                    events.append(
                        SecurityEvent(
                            event_id=eid,
                            rule_id="R-005",
                            event_type="multiple_persons",
                            severity="MEDIUM",
                            timestamp_sec=timestamp_sec,
                            frame_index=frame_index,
                            track_id=None,
                            zone_name="SCENE",
                            reason=f"{len(active_persons)} person tracks active for at least {self.multi_person_min_sec}s.",
                            telemetry_status=t_status,
                            telemetry_summary=t_rec,
                            evidence_path=ev_path,
                        )
                    )
        else:
            self._person_first_multi_sec = None

        return events