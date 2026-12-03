"""Application entry point placeholder for DroneGuard."""
import argparse
import csv
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2

from analyst import SecurityAnalyst
from captioner import SceneCaptioner
from config import AppConfig, get_config
from ingestion import ingest_inputs
from reporter import draw_annotated_frame, generate_session_reports
from rules_engine import RulesEngine
from storage import DroneGuardStorage
from telemetry_pipeline import load_and_validate_telemetry, match_telemetry_at_offset
from video_pipeline import inspect_video_metadata, iter_sampled_frames
from vision_tracker import VisionTracker


def _format_timestamp(timestamp_sec: float) -> str:
    minutes, seconds = divmod(max(0.0, float(timestamp_sec)), 60.0)
    return f"{int(minutes):02d}:{seconds:04.1f}"


def _should_caption_frame(
    timestamp_sec: float,
    last_keyframe_ts: float,
    interval_sec: float,
    has_security_alert: bool,
) -> bool:
    return has_security_alert or timestamp_sec - last_keyframe_ts >= interval_sec


def build_activity_log(
    detection_activity: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> list[str]:
    entries = [
        (
            float(row["timestamp_sec"]),
            f"[{_format_timestamp(float(row['timestamp_sec']))}] "
            f"Frame {row['frame_index']}: {row['objects'] or 'no target detections'}; "
            f"telemetry {row['telemetry_status']}"
            + (
                f"; BLIP scene caption (descriptive, not a confirmed detection): {row['caption']}"
                if row.get("caption") else ""
            ),
        )
        for row in detection_activity
    ]
    entries.extend(
        (
            float(event["timestamp_sec"]),
            f"[{_format_timestamp(float(event['timestamp_sec']))}] "
            f"{str(event['severity']).upper()} {event['event_type']} — {event['reason']}"
        )
        for event in events
        if str(event.get("severity", "")).upper() != "INFO"
    )
    return [line for _, line in sorted(entries, key=lambda entry: entry[0])]


def build_alert_summary(events: list[dict[str, Any]], rules_config: Any | None = None) -> str:
    alerts = [
        event for event in events
        if str(event.get("severity", "")).upper() != "INFO"
    ]
    if alerts:
        counts: dict[str, int] = {}
        for event in alerts:
            event_type = str(event.get("event_type", "security alert")).replace("_", " ")
            counts[event_type] = counts.get(event_type, 0) + 1
        descriptions = ", ".join(
            f"{count} {name}" for name, count in sorted(counts.items())
        )
        return f"{len(alerts)} security alert(s): {descriptions}."
    missing_zones = []
    if rules_config is not None:
        if not rules_config.main_gate_zone:
            missing_zones.append("main-gate loitering")
        if not rules_config.restricted_zone:
            missing_zones.append("restricted-zone entry")
    if missing_zones:
        return (
            "No security-rule alerts triggered. Zone-based rules are unavailable for: "
            f"{', '.join(missing_zones)} (configure polygon coordinates to enable evaluation)."
        )
    return "No security-rule alerts triggered in the analyzed footage."


def create_evidence_clip(
    source_video: str | Path,
    timestamp_sec: float,
    output_path: Path,
    pre_event_sec: float = 3.0,
    post_event_sec: float = 5.0,
) -> str:
    capture = cv2.VideoCapture(str(source_video))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Unable to read source video for evidence clip: {source_video}")
    writer: cv2.VideoWriter | None = None
    try:
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if source_fps <= 0 or width <= 0 or height <= 0 or frame_count <= 0:
            raise RuntimeError(f"Source video metadata is invalid for evidence clip: {source_video}")

        start_frame = max(0, int((timestamp_sec - pre_event_sec) * source_fps))
        end_frame = min(frame_count, int((timestamp_sec + post_event_sec) * source_fps) + 1)
        if end_frame <= start_frame:
            raise RuntimeError(f"Alert timestamp {timestamp_sec}s is outside the source video")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            source_fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Unable to create evidence clip: {output_path}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        written = 0
        for _ in range(end_frame - start_frame):
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            writer.write(frame)
            written += 1
        if written == 0:
            raise RuntimeError(f"No source frames could be read for evidence clip: {output_path}")
        return str(output_path)
    finally:
        if writer is not None:
            writer.release()
        capture.release()


def export_session_csvs(
    output_dir: Path,
    evidence: dict[str, Any],
    activity_log: list[str],
    events: list[dict[str, Any]],
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    detections = evidence.get("all_detections", [])
    detections_by_frame: dict[int, list[dict[str, Any]]] = {}
    for detection in detections:
        detections_by_frame.setdefault(int(detection["frame_index"]), []).append(detection)

    indexed_frames = []
    for frame in evidence.get("frames", []):
        frame_row = dict(frame)
        frame_row["detections"] = detections_by_frame.get(int(frame["frame_index"]), [])
        indexed_frames.append(frame_row)

    activity_rows = [{"log_entry": entry} for entry in activity_log]
    exports = {
        "detections": (output_dir / "detections.csv", detections),
        "alerts": (
            output_dir / "alerts.csv",
            [event for event in events if str(event.get("severity", "")).upper() != "INFO"],
        ),
        "events": (output_dir / "events.csv", events),
        "indexed_frames": (output_dir / "indexed_frames.csv", indexed_frames),
        "activity_log": (output_dir / "activity_log.csv", activity_rows),
    }

    paths: dict[str, str] = {}
    for name, (path, rows) in exports.items():
        fieldnames = sorted({key for row in rows for key in row}) or ["record"]
        with path.open("w", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                    for key, value in row.items()
                })
        paths[name] = str(path)
    return paths


def print_session_output(result: dict[str, Any]) -> None:
    metrics = result["metrics"]
    security_alerts = [
        event for event in result.get("events", [])
        if str(event.get("severity", "")).upper() != "INFO"
    ]
    detections = result.get("detections", [])
    tracks = result.get("track_summaries", [])

    print("\n" + "=" * 78)
    print("DRONEGUARD | SESSION ANALYSIS COMPLETE")
    print("=" * 78)
    print(f"SESSION : {result['session_id']}")
    print(f"SUMMARY : {result['one_sentence_summary']}")

    print("\n[DETECTION LOG]")
    first_detection_by_track: dict[tuple[int, str], dict[str, Any]] = {}
    for detection in detections:
        key = (int(detection["track_id"]), str(detection["class_name"]))
        first_detection_by_track.setdefault(key, detection)
    if first_detection_by_track:
        for detection in sorted(
            first_detection_by_track.values(),
            key=lambda row: (float(row["timestamp_sec"]), int(row["track_id"])),
        ):
            print(
                f"  {_format_timestamp(float(detection['timestamp_sec']))} | "
                f"frame={detection['frame_index']} | {str(detection['class_name']).upper()} "
                f"track={detection['track_id']} confidence={float(detection['confidence']):.0%}"
            )
        print("  -- Track summaries --")
        for track in tracks:
            first = _format_timestamp(float(track["first_seen_sec"]))
            last = _format_timestamp(float(track["last_seen_sec"]))
            peak_confidence = float(track.get("peak_confidence", track.get("mean_confidence", 0.0)))
            frame_range = ""
            if track.get("first_frame_index") is not None and track.get("last_frame_index") is not None:
                frame_range = (
                    f" frames={track['first_frame_index']}..{track['last_frame_index']}"
                )
            print(
                f"  {first}–{last} TRACK {int(track['track_id']):>4} "
                f"{str(track['class_name']).upper():<10} "
                f"observations={track['detection_count']} peak_conf={peak_confidence:.0%}"
                f"{frame_range}"
            )
    else:
        print("  No target-object detections were recorded.")

    print("\n[SECURITY ALERTS]")
    if security_alerts:
        for event in security_alerts:
            print(
                f"  [{str(event['severity']).upper()}] "
                f"{_format_timestamp(float(event['timestamp_sec']))} | "
                f"{event['event_type']}: {event['reason']}"
            )
            if event.get("track_id") is not None:
                print(f"    Track: {event['track_id']} | Zone: {event.get('zone_name') or 'N/A'}")
            print(f"    Telemetry: {event.get('telemetry_status') or 'N/A'}")
            if event.get("evidence_clip_path"):
                print(f"    Evidence clip: {event['evidence_clip_path']}")
            if event.get("evidence_path"):
                print(f"    Snapshot: {event['evidence_path']}")
    else:
        print(f"  {result.get('alert_summary', 'No security-rule alerts triggered.')}")

    print("\n[INDEX]")
    print(
        f"  frames={metrics.get('sampled_frames', 0)} "
        f"detections={len(detections)} tracks={metrics.get('unique_tracks', len(tracks))}"
    )
    print(f"  FRAME IMAGES : {metrics.get('frame_images_dir', 'N/A')}")
    csv_exports = metrics.get("csv_exports", {})
    if csv_exports:
        first_export = next(iter(csv_exports.values()))
        print(f"  CSV EXPORTS  : {Path(first_export).parent}")
        for name, path in csv_exports.items():
            print(f"    {name:<14} {path}")
    print(f"  VIDEO        : {result['annotated_video']}")
    print(f"  REPORTS      : {json.dumps(result['reports'], ensure_ascii=False)}")
    print(f"  ALERT SUMMARY: {result.get('alert_summary', 'No alert summary available.')}")
    print(f"  ACTIVITY LOG : {len(result.get('activity_log', []))} sampled moments indexed")
    print(f"  RUNTIME      : {metrics.get('elapsed_sec', 0)} seconds")
    print(
        "  TIMING       : "
        f"model_load={metrics.get('detector_load_sec', 0):.2f}s | "
        f"detection={metrics.get('detection_sec', 0):.2f}s | "
        f"BLIP={metrics.get('caption_sec', 0):.2f}s"
    )
    if metrics.get("processing_profile") == "fast":
        print("  PROFILE      : FAST (max 1 sampled FPS; BLIP captions disabled)")
    print(
        f"\nSEARCH: python main.py --search-object person --session-id {result['session_id']}"
    )
    print(
        f"ASK   : python main.py --ask \"show me the alert evidence\" "
        f"--session-id {result['session_id']}"
    )


def run_pipeline(
    cfg: AppConfig,
    session_id: str | None = None,
    video_path: str | Path | None = None,
    telemetry_path: str | Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    vid_in = Path(video_path or cfg.video.video_path)
    tel_in = Path(telemetry_path or cfg.telemetry.telemetry_path)

    sid, v_path, t_path = ingest_inputs(
        video_input=vid_in,
        telemetry_input=tel_in,
        sessions_root=cfg.storage.sessions_dir,
        session_id=session_id,
    )

    meta = inspect_video_metadata(v_path)
    telemetry_records = load_and_validate_telemetry(t_path)

    store = DroneGuardStorage(
        db_path=cfg.storage.db_path,
        wal_mode=cfg.storage.wal_mode,
        batch_size=cfg.storage.batch_size,
    )
    store.create_session(sid, v_path, t_path)

    ev_dir = cfg.storage.evidence_dir / sid
    annotated_path = cfg.storage.annotated_dir / f"{sid}_annotated.mp4"
    frames_dir = cfg.storage.frames_dir / sid
    sampled_frames_count = 0
    expected_sample_count = max(
        1,
        min(
            int(cfg.video.max_frames),
            int(math.ceil(float(meta.get("duration_sec", 0.0)) * max(0.1, cfg.video.target_fps))),
        ),
    )
    security_alerts_so_far = 0
    motion_frames_count = 0
    skipped_static_frames = 0
    last_keyframe_ts = -999.0
    telemetry_status_counts: dict[str, int] = {}
    telemetry_changes: list[dict[str, Any]] = []
    previous_telemetry: dict[str, Any] | None = None
    caption_error: str | None = None
    captioning_available = cfg.caption.enabled
    detector_load_sec = 0.0
    detection_sec = 0.0
    caption_sec = 0.0
    writer: cv2.VideoWriter | None = None

    try:
        detector_load_started = time.perf_counter()
        tracker = VisionTracker(
            model_name=cfg.vision.yolo_model,
            imgsz=cfg.vision.imgsz,
            conf_threshold=cfg.vision.conf_threshold,
            iou_threshold=cfg.vision.iou_threshold,
            target_classes=cfg.vision.target_classes,
            class_conf_thresholds=cfg.vision.class_conf_thresholds,
            track_iou_threshold=cfg.vision.track_iou_threshold,
            max_bridged_gap_sec=cfg.vision.max_bridged_gap_sec,
        )
        detector_load_sec = time.perf_counter() - detector_load_started
        rules = RulesEngine(
            restricted_zone=cfg.rules.restricted_zone,
            main_gate_zone=cfg.rules.main_gate_zone,
            loiter_min_sec=cfg.rules.loiter_min_sec,
            loiter_min_obs=cfg.rules.loiter_min_obs,
            stopped_vehicle_min_sec=cfg.rules.stopped_vehicle_min_sec,
            stopped_vehicle_max_disp_px=cfg.rules.stopped_vehicle_max_disp_px,
            multi_person_min_sec=cfg.rules.multi_person_min_sec,
            repeated_entry_min_count=cfg.rules.repeated_entry_min_count,
            save_evidence_frames=cfg.rules.save_evidence_frames,
        )
        captioner = SceneCaptioner(
            model_name=cfg.caption.model_name,
            max_new_tokens=cfg.caption.max_new_tokens,
        ) if cfg.caption.enabled else None

        cfg.storage.annotated_dir.mkdir(parents=True, exist_ok=True)
        frames_dir.mkdir(parents=True, exist_ok=True)
        width, height = int(meta["width"]), int(meta["height"])
        fps = max(0.2, float(cfg.video.target_fps))
        writer = cv2.VideoWriter(
            str(annotated_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Unable to create annotated video: {annotated_path}")

        for sf in iter_sampled_frames(
            video_path=v_path,
            target_fps=cfg.video.target_fps,
            max_frames=cfg.video.max_frames,
            motion_threshold=cfg.video.motion_threshold,
            blur_kernel=cfg.video.blur_kernel,
        ):
            sampled_frames_count += 1
            t_match = match_telemetry_at_offset(
                records=telemetry_records,
                frame_rel_sec=sf.timestamp_sec,
                tolerance_sec=cfg.telemetry.sync_tolerance_sec,
            )
            telemetry_status = str(t_match.get("status", "NO_TELEMETRY"))
            telemetry_status_counts[telemetry_status] = telemetry_status_counts.get(telemetry_status, 0) + 1
            telemetry_record = t_match.get("record")
            changes: list[str] = []
            if telemetry_record is not None:
                for field in ("battery", "link_quality"):
                    current_value = telemetry_record.get(field)
                    previous_value = previous_telemetry.get(field) if previous_telemetry else None
                    if current_value is not None and previous_value is not None and current_value != previous_value:
                        changes.append(f"{field} changed from {previous_value} to {current_value}")
                if changes:
                    telemetry_change = {
                        "timestamp_sec": sf.timestamp_sec,
                        "frame_index": sf.frame_index,
                        "changes": changes,
                    }
                    telemetry_changes.append(telemetry_change)
                previous_telemetry = telemetry_record
                t_match["record"] = {**telemetry_record, "changes": changes}

            matched_pairs = []
            if sf.has_motion:
                motion_frames_count += 1
                detection_started = time.perf_counter()
                dets = tracker.detect(sf.frame_bgr)
                detection_sec += time.perf_counter() - detection_started
                matched_pairs = tracker.update(sf.frame_index, sf.timestamp_sec, dets)
                for det, tid in matched_pairs:
                    store.add_detection_record(
                        session_id=sid,
                        frame_index=sf.frame_index,
                        timestamp_sec=sf.timestamp_sec,
                        track_id=tid,
                        class_name=det.class_name,
                        confidence=det.confidence,
                        bbox=det.bbox,
                    )
            else:
                skipped_static_frames += 1

            active_tracks = {
                track_id: track
                for track_id, track in tracker.tracks.items()
                if sf.timestamp_sec - track.last_seen_sec <= max(0.75, 2.0 / max(cfg.video.target_fps, 0.1))
            }
            triggered_events = rules.evaluate(
                frame_index=sf.frame_index,
                timestamp_sec=sf.timestamp_sec,
                frame_bgr=sf.frame_bgr,
                matched_pairs=matched_pairs,
                active_tracks=active_tracks,
                telemetry_match=t_match,
                evidence_dir=ev_dir,
            )
            security_alerts_so_far += sum(
                1 for event in triggered_events if str(event.severity).upper() != "INFO"
            )
            if (
                sampled_frames_count == 1
                or sampled_frames_count % 10 == 0
                or sampled_frames_count == expected_sample_count
            ):
                print(
                    f"[PROGRESS] frame {sampled_frames_count}/{expected_sample_count} "
                    f"at {_format_timestamp(sf.timestamp_sec)} | "
                    f"detections={len(matched_pairs)} | alerts_so_far={security_alerts_so_far}"
                )

            has_security_alert = any(
                str(event.severity).upper() != "INFO" for event in triggered_events
            )
            frame_caption = ""
            should_caption = _should_caption_frame(
                timestamp_sec=sf.timestamp_sec,
                last_keyframe_ts=last_keyframe_ts,
                interval_sec=cfg.caption.keyframe_interval_sec,
                has_security_alert=has_security_alert,
            )
            if captioner is not None and captioning_available and should_caption:
                caption_started = time.perf_counter()
                try:
                    frame_caption = captioner.caption_bgr_frame(sf.frame_bgr)
                except (OSError, RuntimeError, ValueError) as exc:
                    captioning_available = False
                    caption_error = f"{type(exc).__name__}: {exc}"
                    print(f"WARNING: BLIP captioning unavailable; continuing without captions: {caption_error}")
                finally:
                    caption_sec += time.perf_counter() - caption_started
                last_keyframe_ts = sf.timestamp_sec

            active_alerts = [
                event.event_type for event in triggered_events
                if event.severity != "INFO"
            ]
            annotated_frame = draw_annotated_frame(
                frame_bgr=sf.frame_bgr,
                timestamp_sec=sf.timestamp_sec,
                matched_pairs=matched_pairs,
                restricted_zone=cfg.rules.restricted_zone,
                main_gate_zone=cfg.rules.main_gate_zone,
                telemetry_match=t_match,
                active_alerts=active_alerts,
            )
            writer.write(annotated_frame)
            frame_image = annotated_frame
            frame_height, frame_width = frame_image.shape[:2]
            if frame_width > 1280:
                scaled_height = round(frame_height * 1280 / frame_width)
                frame_image = cv2.resize(frame_image, (1280, scaled_height), interpolation=cv2.INTER_AREA)
            frame_image_path = frames_dir / f"frame_{sf.frame_index:08d}.jpg"
            if not cv2.imwrite(str(frame_image_path), frame_image, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                raise OSError(f"Unable to save sampled frame image: {frame_image_path}")
            for ev in triggered_events:
                ev.caption = frame_caption
                if ev.evidence_path:
                    if not cv2.imwrite(ev.evidence_path, annotated_frame):
                        raise OSError(f"Unable to write annotated evidence snapshot: {ev.evidence_path}")
                store.add_event(sid, ev)

            store.add_frame_record(
                session_id=sid,
                frame_index=sf.frame_index,
                timestamp_sec=sf.timestamp_sec,
                motion_score=sf.motion_score,
                has_motion=sf.has_motion,
                telemetry_match=t_match,
                caption=frame_caption,
            )
            if sampled_frames_count % 10 == 0:
                store.flush()

        store.flush()
        analyst = SecurityAnalyst(
            storage=store,
            use_ollama=cfg.analyst.use_ollama,
            ollama_url=cfg.analyst.ollama_url,
            ollama_model=cfg.analyst.ollama_model,
            timeout_sec=cfg.analyst.timeout_sec,
        )
        one_sentence_summary = analyst.generate_one_sentence_summary(sid)

        elapsed_sec = round(time.perf_counter() - t0, 3)
        evidence = store.get_session_evidence(sid)
        events = evidence["events"]
        event_clips: dict[str, str] = {}
        clips_dir = ev_dir / "clips"
        for event in events:
            if str(event.get("severity", "")).upper() == "INFO":
                continue
            clip_path = clips_dir / f"{event['event_id']}.mp4"
            event["evidence_clip_path"] = create_evidence_clip(
                source_video=v_path,
                timestamp_sec=float(event["timestamp_sec"]),
                output_path=clip_path,
                pre_event_sec=cfg.rules.evidence_clip_pre_sec,
                post_event_sec=cfg.rules.evidence_clip_post_sec,
            )
            event_clips[str(event["event_id"])] = event["evidence_clip_path"]
        security_events = [event for event in events if event.get("severity") != "INFO"]
        detection_notifications = [event for event in events if event.get("severity") == "INFO"]
        activity_log = build_activity_log(store.get_detection_activity(sid), events)
        alert_summary = build_alert_summary(events, cfg.rules)
        csv_exports = export_session_csvs(
            output_dir=cfg.storage.db_path.parent / "csv" / sid,
            evidence=evidence,
            activity_log=activity_log,
            events=events,
        )
        metrics = {
            "video_metadata": meta,
            "telemetry_records_valid": len(telemetry_records),
            "sampled_frames": sampled_frames_count,
            "motion_frames_processed": motion_frames_count,
            "skipped_static_frames": skipped_static_frames,
            "events_triggered": len(security_events),
            "detection_notifications": len(detection_notifications),
            "blip_caption_calls": captioner.caption_calls if captioner else 0,
            "caption_error": caption_error,
            "telemetry_status_counts": telemetry_status_counts,
            "telemetry_changes": telemetry_changes,
            "confidence_thresholds": cfg.vision.class_conf_thresholds,
            "configured_zones": {
                "main_gate_zone": bool(cfg.rules.main_gate_zone),
                "restricted_zone": bool(cfg.rules.restricted_zone),
            },
            "rule_thresholds": {
                "loiter_min_sec": cfg.rules.loiter_min_sec,
                "loiter_min_obs": cfg.rules.loiter_min_obs,
                "stopped_vehicle_min_sec": cfg.rules.stopped_vehicle_min_sec,
                "stopped_vehicle_max_disp_px": cfg.rules.stopped_vehicle_max_disp_px,
                "multi_person_min_sec": cfg.rules.multi_person_min_sec,
            },
            "event_clips": event_clips,
            "alert_summary": alert_summary,
            "unique_tracks": sum(int(row["unique_tracks"]) for row in evidence["class_counts"]),
            "detection_records": len(evidence["all_detections"]),
            "cyclist_candidate_pairs": len(evidence["cyclist_candidates"]),
            "annotated_video": str(annotated_path),
            "frame_images_dir": str(frames_dir),
            "frame_images_count": sampled_frames_count,
            "elapsed_sec": elapsed_sec,
            "detector_load_sec": round(detector_load_sec, 3),
            "detection_sec": round(detection_sec, 3),
            "caption_sec": round(caption_sec, 3),
            "processing_profile": "fast" if cfg.video.fast_mode else "standard",
            "csv_exports": csv_exports,
        }
        reports = generate_session_reports(
            reports_dir=cfg.storage.reports_dir,
            session_id=sid,
            summary=one_sentence_summary,
            metrics=metrics,
            events=events,
            class_counts=evidence["class_counts"],
            captions=evidence["captions"],
            annotated_video_path=str(annotated_path),
        )
        metrics["reports"] = reports
        store.finalize_session(sid, one_sentence_summary, metrics, status="COMPLETED")

        return {
            "session_id": sid,
            "one_sentence_summary": one_sentence_summary,
            "metrics": metrics,
            "events": events,
            "activity_log": activity_log,
            "detections": evidence["all_detections"],
            "track_summaries": evidence["track_summaries"],
            "alert_summary": alert_summary,
            "annotated_video": str(annotated_path),
            "reports": reports,
        }
    except Exception as exc:
        store.finalize_session(
            sid,
            f"Run failed: {type(exc).__name__}: {exc}",
            {"error": f"{type(exc).__name__}: {exc}"},
            status="FAILED",
        )
        raise
    finally:
        if writer is not None:
            writer.release()
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="DroneGuard Security Analyst Pipeline")
    parser.add_argument("--video", type=str, default=None, help="Path to drone video file")
    parser.add_argument("--telemetry", type=str, default=None, help="Path to telemetry CSV/JSON file")
    parser.add_argument("--fps", type=float, default=None, help="Override target sampling FPS")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use at most 1 sampled FPS and skip BLIP captions for faster analysis",
    )
    parser.add_argument("--serve", action="store_true", help="Launch local browser upload UI")
    parser.add_argument("--ask", type=str, default=None, help="Ask a follow-up question on the latest session")
    parser.add_argument("--session-id", type=str, default=None, help="Session to search (defaults to latest)")
    parser.add_argument("--search-object", type=str, default=None, help="Search detections by object class, e.g. truck")
    parser.add_argument("--search-caption", type=str, default=None, help="Search indexed BLIP scene captions")
    parser.add_argument("--from-time", type=float, default=None, help="Search start time in seconds")
    parser.add_argument("--to-time", type=float, default=None, help="Search end time in seconds")
    args = parser.parse_args()

    cfg = get_config()
    if args.fps is not None:
        cfg.video.target_fps = args.fps
    if args.fast:
        cfg.video.target_fps = min(cfg.video.target_fps, 1.0)
        cfg.video.fast_mode = True
        cfg.caption.enabled = False

    if args.serve:
        from server import serve
        serve()
        return

    if (
        args.search_object is not None
        or args.search_caption is not None
        or args.from_time is not None
        or args.to_time is not None
    ):
        store = DroneGuardStorage(
            cfg.storage.db_path,
            wal_mode=cfg.storage.wal_mode,
            batch_size=cfg.storage.batch_size,
        )
        try:
            sid = args.session_id or store.get_latest_session_id()
            if not sid:
                print("No session found in database yet.")
                return
            matches = store.search_detections(
                session_id=sid,
                class_name=args.search_object,
                start_sec=args.from_time,
                end_sec=args.to_time,
            )
            caption_matches = store.search_captions(
                session_id=sid,
                query=args.search_caption,
                start_sec=args.from_time,
                end_sec=args.to_time,
            )
            filters = [f"object={args.search_object}"] if args.search_object else []
            if args.from_time is not None:
                filters.append(f"from={_format_timestamp(args.from_time)}")
            if args.to_time is not None:
                filters.append(f"to={_format_timestamp(args.to_time)}")
            print(f"Indexed detection search ({sid}; {', '.join(filters) or 'all detections'}):")
            if not matches:
                print("  No matching detections.")
            for row in matches:
                print(
                    f"  [{_format_timestamp(float(row['timestamp_sec']))}] "
                    f"{str(row['class_name']).upper()} Track {row['track_id']} "
                    f"({float(row['confidence']):.0%}; frame {row['frame_index']})"
                )
            if args.search_caption is not None:
                print(
                    f"BLIP caption matches ({len(caption_matches)}; generated descriptions, "
                    "not object detections):"
                )
                if caption_matches:
                    for row in caption_matches:
                        print(
                            f"  [{_format_timestamp(float(row['timestamp_sec']))}] "
                            f"Frame {row['frame_index']}: {row['caption']}"
                        )
                else:
                    print("  No matching BLIP captions.")
        except ValueError as exc:
            parser.error(str(exc))
        finally:
            store.close()
        return

    if args.ask:
        store = DroneGuardStorage(cfg.storage.db_path, wal_mode=cfg.storage.wal_mode, batch_size=cfg.storage.batch_size)
        try:
            sid = args.session_id or store.get_latest_session_id()
            if not sid:
                print("No session found in database yet.")
                return
            analyst = SecurityAnalyst(
                storage=store,
                use_ollama=cfg.analyst.use_ollama,
                ollama_url=cfg.analyst.ollama_url,
                ollama_model=cfg.analyst.ollama_model,
                timeout_sec=cfg.analyst.timeout_sec,
            )
            res = analyst.answer_question(sid, args.ask)
            print(res["answer"])
        finally:
            store.close()
        return

    out = run_pipeline(cfg=cfg, video_path=args.video, telemetry_path=args.telemetry)
    print_session_output(out)


if __name__ == "__main__":
    main()