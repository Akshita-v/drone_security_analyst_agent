"""Analysis placeholder for DroneGuard."""
import json
import re
from typing import Any
from urllib import error, request

from storage import DroneGuardStorage

SYSTEM_PROMPT = (
    "You are the DroneGuard security analyst. Use ONLY the provided evidence. "
    "Do not invent objects, people, timestamps, telemetry values, or events. "
    "Never change severity levels assigned by the rule engine. "
    "Cite event IDs and timestamps when present. If data is missing, state that clearly."
)


def _format_video_time(timestamp_sec: float) -> str:
    minutes, seconds = divmod(max(0.0, timestamp_sec), 60.0)
    return f"{int(minutes):02d}:{seconds:04.1f}"


def _representative_detections(
    detections: list[dict[str, Any]],
    max_tracks: int = 3,
) -> list[dict[str, Any]]:
    best_by_track: dict[tuple[str, int], dict[str, Any]] = {}
    for detection in detections:
        key = (str(detection["class_name"]), int(detection["track_id"]))
        current = best_by_track.get(key)
        rank = (
            float(detection.get("confidence") or 0.0),
            (float(detection.get("x2") or 0.0) - float(detection.get("x1") or 0.0))
            * (float(detection.get("y2") or 0.0) - float(detection.get("y1") or 0.0)),
        )
        current_rank = (
            float(current.get("confidence") or 0.0),
            (float(current.get("x2") or 0.0) - float(current.get("x1") or 0.0))
            * (float(current.get("y2") or 0.0) - float(current.get("y1") or 0.0)),
        ) if current else (-1.0, -1.0)
        if rank > current_rank:
            best_by_track[key] = detection

    return sorted(
        best_by_track.values(),
        key=lambda row: (
            0 if str(row["class_name"]).lower() == "person" else 1,
            -float(row.get("confidence") or 0.0),
            float(row.get("timestamp_sec") or 0.0),
            int(row["track_id"]),
        ),
    )[:max_tracks]


class SecurityAnalyst:
    def __init__(
        self,
        storage: DroneGuardStorage,
        use_ollama: bool = True,
        ollama_url: str = "http://localhost:11434/api/generate",
        ollama_model: str = "llama3.2",
        timeout_sec: int = 30,
    ) -> None:
        self.storage = storage
        self.use_ollama = use_ollama
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        self.timeout_sec = timeout_sec

    def _call_ollama(self, prompt: str) -> str | None:
        if not self.use_ollama:
            return None
        payload = json.dumps({
            "model": self.ollama_model,
            "system": SYSTEM_PROMPT,
            "prompt": prompt,
            "stream": False,
        }).encode("utf-8")

        req = request.Request(
            self.ollama_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                text = (body.get("response") or "").strip()
                return text if text else None
        except (error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return None

    def generate_one_sentence_summary(self, session_id: str) -> str:
        ev = self.storage.get_session_evidence(session_id)
        events = ev.get("events", [])
        security_events = [event for event in events if str(event.get("severity", "")).upper() != "INFO"]
        detection_notifications = [event for event in events if str(event.get("severity", "")).upper() == "INFO"]
        counts = ev.get("class_counts", [])
        captions = ev.get("captions", [])
        frames = ev.get("frames", [])
        tracks = ev.get("track_summaries", [])
        cyclist_candidates = ev.get("cyclist_candidates", [])

        if security_events:
            top_types = ", ".join(sorted({f"{e['event_type']} ({e['severity']}, {e['event_id']} @ {e['timestamp_sec']}s)" for e in security_events}))
            fallback = f"DroneGuard triggered {len(security_events)} security alert(s)—{top_types}."
        elif counts:
            obj_desc = ", ".join(
                f"{c['unique_tracks']} {c['class_name']} track(s)"
                for c in counts
            )
            fallback = (
                f"DroneGuard logged {obj_desc}; track counts are detector tracks, not verified real-world "
                f"object counts. It recorded {len(detection_notifications)} informational person-detection "
                "notification(s) and triggered no deterministic security rule violations."
            )
        elif captions:
            fallback = f"DroneGuard monitored the scene ({captions[-1]['caption']}) with no security rule events triggered."
        else:
            fallback = "DroneGuard completed the inspection run with no tracked security events or detections recorded."

        prompt = (
            "Write strictly ONE concise sentence summarizing the drone security session from this evidence:\n"
            + json.dumps({
                "security_events": security_events[:10],
                "person_detection_notifications": len(detection_notifications),
                "class_counts": counts,
                "tracks": tracks[:30],
                "cyclist_candidates": cyclist_candidates,
                "latest_caption": captions[-1] if captions else None,
                "frame_count": len(frames),
                "telemetry_status_counts": _count_frame_statuses(frames),
            }, default=str)
        )
        llm_out = self._call_ollama(prompt)
        if llm_out:
            first_sentence = llm_out.replace("\n", " ").split(".")[0].strip()
            return (first_sentence + ".") if first_sentence else fallback
        return fallback

    def answer_question(self, session_id: str, question: str) -> dict[str, Any]:
        ev = self.storage.get_session_evidence(session_id)
        events = [
            event for event in ev.get("events", [])
            if str(event.get("severity", "")).upper() != "INFO"
        ]
        counts = ev.get("class_counts", [])
        captions = ev.get("captions", [])
        frames = ev.get("frames", [])
        tracks = ev.get("track_summaries", [])
        cyclist_candidates = ev.get("cyclist_candidates", [])
        session = ev.get("session") or {}
        try:
            session_metrics = json.loads(session.get("metrics_json") or "{}")
        except json.JSONDecodeError:
            session_metrics = {}
        configured_zones = session_metrics.get("configured_zones") or {}

        q_lower = question.lower()
        object_query_patterns = {
            "person": r"\b(?:person|persons|people|cyclists?|riders?)\b",
            "bicycle": r"\b(?:bicycle|bicycles|bike|bikes)\b",
            "car": r"\bcars?\b",
            "motorcycle": r"\b(?:motorcycle|motorcycles|motorbike|motorbikes)\b",
            "bus": r"\bbuses?\b",
            "truck": r"\btrucks?\b",
            "kite": r"\bkites?\b",
        }
        requested_class = next(
            (
                class_name for class_name, pattern in object_query_patterns.items()
                if re.search(pattern, q_lower)
            ),
            None,
        )
        cited_detections = (
            self.storage.search_detections(session_id, class_name=requested_class, limit=500)
            if requested_class else []
        )
        cyclist_question = any(term in q_lower for term in ("cycl", "rider", "bicycle", "bike"))
        if requested_class == "person" and cyclist_question and cyclist_candidates:
            cyclist_person_tracks = {
                int(candidate["person_track_id"]) for candidate in cyclist_candidates
            }
            cited_detections = [
                row for row in cited_detections
                if int(row["track_id"]) in cyclist_person_tracks
            ]
        alert_question = any(
            term in q_lower for term in ("alert", "alerts", "security event", "rule violation")
        )
        wants_representative_frames = any(
            term in q_lower
            for term in ("report", "summary", "footage", "evidence", "what happened", "what did you see")
        )
        caption_question = any(term in q_lower for term in ("blip", "caption", "scene"))
        cited_captions = (
            self.storage.search_captions(session_id, limit=50)
            if caption_question else []
        )
        matching_events = [
            e for e in events
            if any(tok in f"{e['event_type']} {e['zone_name']} {e['reason']} {e['severity']}".lower()
                   for tok in q_lower.split() if len(tok) > 3)
        ]
        if not matching_events and alert_question:
            matching_events = events

        representative_detections: list[dict[str, Any]] = []
        if not (alert_question and matching_events):
            if requested_class:
                representative_detections = _representative_detections(cited_detections)
            elif wants_representative_frames:
                all_detections = self.storage.search_detections(session_id, limit=500)
                people = [
                    row for row in all_detections
                    if str(row.get("class_name", "")).lower() == "person"
                ]
                representative_detections = _representative_detections(people or all_detections)

        deterministic_answer = self._build_deterministic_answer(
            question,
            matching_events,
            counts,
            captions,
            frames,
            tracks,
            cyclist_candidates,
            configured_zones,
        )
        telemetry_question = any(
            term in q_lower for term in ("telemetry", "battery", "link", "sync", "altitude", "speed")
        )
        focused_object_question = (
            requested_class is not None
            and not (alert_question and matching_events)
            and not caption_question
            and not telemetry_question
        )
        if focused_object_question:
            class_row = next(
                (row for row in counts if str(row["class_name"]).lower() == requested_class),
                None,
            )
            if not cited_detections:
                deterministic_answer = f"No indexed {requested_class} detections were recorded."
            else:
                detection_details = "; ".join(
                    f"Track {row['track_id']} at "
                    f"{_format_video_time(float(row['timestamp_sec']))} "
                    f"(confidence {float(row['confidence']):.0%})"
                    for row in representative_detections
                )
                unique_tracks = int(class_row["unique_tracks"]) if class_row else 0
                deterministic_answer = (
                    f"Recorded {len(cited_detections)} {requested_class} detection(s) across "
                    f"{unique_tracks} detector track(s). Showing {len(representative_detections)} "
                    f"representative cropped frame(s): {detection_details}. Detector tracks are "
                    "not guaranteed to equal unique real-world people."
                )
                if requested_class == "person" and cyclist_question:
                    if cyclist_candidates:
                        deterministic_answer += (
                            f" The index has {len(cyclist_candidates)} possible person/bicycle overlap "
                            "pair(s); these are visual candidates, not identity-confirmed rider counts."
                        )
                    else:
                        deterministic_answer += (
                            " No person/bicycle overlap pair was recorded, so riding relationships "
                            "could not be verified."
                        )
        if caption_question:
            if cited_captions:
                caption_details = "; ".join(
                    f"{_format_video_time(float(row['timestamp_sec']))}: {row['caption']}"
                    for row in cited_captions[-10:]
                )
                deterministic_answer += (
                    f" BLIP scene captions from indexed frames: {caption_details}. "
                    "These are generated descriptions and may be inaccurate; they do not confirm object detections."
                )
            else:
                deterministic_answer += (
                    " No BLIP scene captions are indexed for this session. "
                    "Generated captions, when available, are descriptions rather than confirmed object detections."
                )

        prompt = (
            f"Question: {question}\n"
            f"Evidence:\n{json.dumps({'events': matching_events[:8], 'class_counts': counts, 'tracks': tracks[:30], 'cyclist_candidates': cyclist_candidates, 'captions': captions[-5:], 'frames': frames[-30:]}, default=str)}\n"
            "Answer the question directly using only the recorded evidence. "
            "Counts are detector observations and unique tracks, not guaranteed real-world totals. "
            "People and bicycles are separate classes; do not claim someone is riding unless the records establish it. "
            "Do not infer a kite from a scene caption. State when the database has no such detection."
        )
        evidence_question = any(
            term in q_lower
            for term in (
                "person", "people", "cycl", "bicycle", "bike", "kite", "rider",
                "car", "motorcycle", "bus", "truck",
                "blip", "caption", "scene",
                "track", "movement", "moving", "where", "when", "alert", "rule",
                "telemetry", "battery", "link", "sync", "altitude", "speed",
                "report", "summary", "footage", "evidence", "detection",
                "object", "event", "session", "what", "how many",
            )
        )
        llm_answer = None if evidence_question else self._call_ollama(prompt)
        answer = deterministic_answer if evidence_question else (llm_answer or deterministic_answer)

        return {
            "session_id": session_id,
            "question": question,
            "answer": answer,
            "used_ollama": bool(llm_answer and not evidence_question),
            "cited_event_ids": [e["event_id"] for e in matching_events],
            "cited_detections": representative_detections,
            "detection_count": len(cited_detections),
            "cited_captions": cited_captions[-10:],
        }

    def _build_deterministic_answer(
        self,
        question: str,
        events: list[dict[str, Any]],
        counts: list[dict[str, Any]],
        captions: list[dict[str, Any]],
        frames: list[dict[str, Any]],
        tracks: list[dict[str, Any]],
        cyclist_candidates: list[dict[str, Any]],
        configured_zones: dict[str, bool],
    ) -> str:
        parts: list[str] = []
        class_summary = ", ".join(
            f"{row['class_name']}: {row['unique_tracks']} unique track(s), {row['count']} detection(s)"
            for row in counts
        )
        if class_summary:
            parts.append(f"Recorded object detections: {class_summary}.")
        else:
            parts.append("No configured target objects were recorded in the session database.")

        question_lower = question.lower()
        if any(term in question_lower for term in ("person", "people", "cycl", "bicycle", "bike", "kite", "rider")):
            class_names = {str(row["class_name"]).lower() for row in counts}
            if "kite" not in class_names:
                parts.append("No high-confidence kite detection was recorded (kite detections require confidence >= 0.35).")
            if any(term in question_lower for term in ("cycl", "bicycle", "bike", "rider")):
                person_tracks = next(
                    (int(row["unique_tracks"]) for row in counts if str(row["class_name"]).lower() == "person"),
                    0,
                )
                bicycle_tracks = next(
                    (int(row["unique_tracks"]) for row in counts if str(row["class_name"]).lower() == "bicycle"),
                    0,
                )
                parts.append(
                    f"The session logged {person_tracks} person track(s) and {bicycle_tracks} bicycle track(s), "
                    f"with {len(cyclist_candidates)} possible person/bicycle overlap pair(s). "
                    "This does not verify an exact count of three cyclists because tracks can split one person "
                    "and the rider associations are geometric candidates."
                )
                if cyclist_candidates:
                    pairs = "; ".join(
                        f"person Track {pair['person_track_id']} overlaps bicycle Track {pair['bicycle_track_id']} "
                        f"in {pair['observations']} sampled frame(s)"
                        for pair in cyclist_candidates[:5]
                    )
                    parts.append(
                        f"Possible rider evidence from overlapping person/bicycle boxes: {pairs}. "
                        "These are visual co-detection candidates, not identity-confirmed rider counts."
                    )
                else:
                    parts.append(
                        "People and bicycles are tracked separately; no overlapping person/bicycle boxes were "
                        "recorded, so rider relationships could not be verified."
                    )

        if tracks:
            track_details = "; ".join(
                f"Track {track['track_id']} ({track['class_name']}) was detected {track['detection_count']} time(s), "
                f"from {track['first_seen_sec']}s to {track['last_seen_sec']}s "
                f"(mean confidence {track['mean_confidence']})"
                for track in tracks[:8]
            )
            parts.append(f"Track evidence: {track_details}.")

        if events:
            event_details = "; ".join(
                f"{event['event_type']} [{event['event_id']}, {event['severity']}] at "
                f"{event['timestamp_sec']}s in {event['zone_name']}: {event['reason']} "
                f"(telemetry {event['telemetry_status']})"
                for event in events[:5]
            )
            parts.append(f"Triggered security alerts: {event_details}.")
        else:
            parts.append("No security-rule alerts were recorded for the session.")
            missing_zones = [name for name, configured in configured_zones.items() if not configured]
            if missing_zones and any(term in question_lower for term in ("alert", "rule", "why")):
                parts.append(
                    "Zone-based alert rules cannot evaluate zones that are not configured: "
                    + ", ".join(missing_zones)
                    + "."
                )

        statuses = _count_frame_statuses(frames)
        if statuses:
            status_text = ", ".join(f"{key}: {value} frame(s)" for key, value in sorted(statuses.items()))
            parts.append(f"Telemetry synchronization across sampled frames: {status_text}.")

        if any(term in question_lower for term in ("telemetry", "battery", "link", "sync", "altitude", "speed")):
            records = []
            changes = []
            for frame in frames:
                raw = frame.get("telemetry_json")
                if not raw:
                    continue
                try:
                    telemetry = json.loads(raw) if isinstance(raw, str) else raw
                except json.JSONDecodeError:
                    continue
                if telemetry:
                    records.append((float(frame.get("timestamp_sec") or 0), telemetry))
                    changes.extend(
                        f"{frame.get('timestamp_sec', 0)}s {change}"
                        for change in telemetry.get("changes", [])
                    )
            for field in ("battery", "altitude_m", "speed_mps", "link_quality"):
                present = [(timestamp, record.get(field)) for timestamp, record in records if record.get(field) is not None]
                if present:
                    parts.append(
                        f"{field}: {present[0][1]} at {present[0][0]}s to "
                        f"{present[-1][1]} at {present[-1][0]}s."
                    )
                else:
                    parts.append(f"{field}: no valid values were recorded.")
            if changes:
                parts.append("Logged telemetry changes: " + "; ".join(changes[:6]) + ".")
            elif not records:
                parts.append("No aligned telemetry values were recorded.")

        if captions and any(term in question_lower for term in ("caption", "scene", "image")):
            parts.append(
                f"Latest sampled-frame caption at {captions[-1]['timestamp_sec']}s: "
                f"{captions[-1]['caption']}."
            )
        return " ".join(parts)

def _count_frame_statuses(frames: list[dict[str, Any]]) -> dict[str, int]:
    statuses: dict[str, int] = {}
    for frame in frames:
        status = str(frame.get("telemetry_status") or "UNKNOWN")
        statuses[status] = statuses.get(status, 0) + 1
    return statuses
