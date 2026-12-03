"""Storage placeholder for DroneGuard."""
import json
from pathlib import Path
import sqlite3
from typing import Any

from rules_engine import SecurityEvent


class DroneGuardStorage:
    def __init__(self, db_path: str | Path, wal_mode: bool = True, batch_size: int = 25) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.batch_size = max(1, int(batch_size))
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        if wal_mode:
            self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()
        self._frame_buffer: list[tuple[Any, ...]] = []
        self._detection_buffer: list[tuple[Any, ...]] = []
        self._event_buffer: list[tuple[Any, ...]] = []

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                video_path TEXT NOT NULL,
                telemetry_path TEXT NOT NULL,
                status TEXT NOT NULL,
                summary_text TEXT DEFAULT '',
                metrics_json TEXT DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS frames (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                frame_index INTEGER NOT NULL,
                timestamp_sec REAL NOT NULL,
                motion_score REAL NOT NULL,
                has_motion INTEGER NOT NULL,
                telemetry_status TEXT NOT NULL,
                telemetry_delta_sec REAL,
                telemetry_json TEXT,
                caption TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                frame_index INTEGER NOT NULL,
                timestamp_sec REAL NOT NULL,
                track_id INTEGER NOT NULL,
                class_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                x1 REAL NOT NULL,
                y1 REAL NOT NULL,
                x2 REAL NOT NULL,
                y2 REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                rule_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                timestamp_sec REAL NOT NULL,
                frame_index INTEGER NOT NULL,
                track_id INTEGER,
                zone_name TEXT NOT NULL,
                reason TEXT NOT NULL,
                telemetry_status TEXT NOT NULL,
                telemetry_json TEXT,
                evidence_path TEXT,
                caption TEXT DEFAULT ''
            );
            """
        )
        self.conn.commit()

    def create_session(self, session_id: str, video_path: str | Path, telemetry_path: str | Path) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO sessions (session_id, video_path, telemetry_path, status)
            VALUES (?, ?, ?, 'RUNNING')
            """,
            (session_id, str(video_path), str(telemetry_path)),
        )
        self.conn.commit()

    def add_frame_record(
        self,
        session_id: str,
        frame_index: int,
        timestamp_sec: float,
        motion_score: float,
        has_motion: bool,
        telemetry_match: dict[str, Any],
        caption: str = "",
    ) -> None:
        t_rec = telemetry_match.get("record")
        self._frame_buffer.append(
            (
                session_id,
                frame_index,
                timestamp_sec,
                motion_score,
                1 if has_motion else 0,
                telemetry_match.get("status", "NO_TELEMETRY"),
                telemetry_match.get("delta_sec"),
                json.dumps(t_rec) if t_rec is not None else None,
                caption,
            )
        )
        if len(self._frame_buffer) >= self.batch_size:
            self.flush()

    def add_detection_record(
        self,
        session_id: str,
        frame_index: int,
        timestamp_sec: float,
        track_id: int,
        class_name: str,
        confidence: float,
        bbox: tuple[float, float, float, float],
    ) -> None:
        self._detection_buffer.append(
            (
                session_id,
                frame_index,
                timestamp_sec,
                track_id,
                class_name,
                confidence,
                bbox[0],
                bbox[1],
                bbox[2],
                bbox[3],
            )
        )
        if len(self._detection_buffer) >= self.batch_size:
            self.flush()

    def add_event(self, session_id: str, event: SecurityEvent) -> None:
        self._event_buffer.append(
            (
                event.event_id,
                session_id,
                event.rule_id,
                event.event_type,
                event.severity,
                event.timestamp_sec,
                event.frame_index,
                event.track_id,
                event.zone_name,
                event.reason,
                event.telemetry_status,
                json.dumps(event.telemetry_summary) if event.telemetry_summary is not None else None,
                event.evidence_path,
                event.caption,
            )
        )
        if len(self._event_buffer) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        cur = self.conn.cursor()
        if self._frame_buffer:
            cur.executemany(
                """
                INSERT INTO frames (
                    session_id, frame_index, timestamp_sec, motion_score, has_motion,
                    telemetry_status, telemetry_delta_sec, telemetry_json, caption
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._frame_buffer,
            )
            self._frame_buffer.clear()

        if self._detection_buffer:
            cur.executemany(
                """
                INSERT INTO detections (
                    session_id, frame_index, timestamp_sec, track_id, class_name,
                    confidence, x1, y1, x2, y2
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._detection_buffer,
            )
            self._detection_buffer.clear()

        if self._event_buffer:
            cur.executemany(
                """
                INSERT OR REPLACE INTO events (
                    event_id, session_id, rule_id, event_type, severity, timestamp_sec,
                    frame_index, track_id, zone_name, reason, telemetry_status,
                    telemetry_json, evidence_path, caption
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._event_buffer,
            )
            self._event_buffer.clear()

        self.conn.commit()

    def finalize_session(self, session_id: str, summary_text: str, metrics: dict[str, Any], status: str = "COMPLETED") -> None:
        self.flush()
        self.conn.execute(
            """
            UPDATE sessions
            SET status = ?, summary_text = ?, metrics_json = ?
            WHERE session_id = ?
            """,
            (status, summary_text, json.dumps(metrics), session_id),
        )
        self.conn.commit()

    def get_session_evidence(self, session_id: str) -> dict[str, Any]:
        sess_row = self.conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        events = [
            dict(r) for r in self.conn.execute(
                "SELECT * FROM events WHERE session_id = ? ORDER BY timestamp_sec ASC", (session_id,)
            ).fetchall()
        ]
        captions = [
            dict(r) for r in self.conn.execute(
                """
                SELECT frame_index, timestamp_sec, caption, telemetry_status, telemetry_json
                FROM frames
                WHERE session_id = ? AND caption != ''
                ORDER BY timestamp_sec ASC
                """,
                (session_id,),
            ).fetchall()
        ]
        class_counts = [
            dict(r) for r in self.conn.execute(
                """
                SELECT class_name, COUNT(*) AS count, COUNT(DISTINCT track_id) AS unique_tracks
                FROM detections
                WHERE session_id = ?
                GROUP BY class_name
                """,
                (session_id,),
            ).fetchall()
        ]
        frames = [
            dict(r) for r in self.conn.execute(
                """
                SELECT frame_index, timestamp_sec, motion_score, has_motion,
                       telemetry_status, telemetry_delta_sec, telemetry_json, caption
                FROM frames
                WHERE session_id = ?
                ORDER BY frame_index ASC
                """,
                (session_id,),
            ).fetchall()
        ]
        track_summaries = [
            dict(r) for r in self.conn.execute(
                """
                SELECT track_id, class_name, COUNT(*) AS detection_count,
                       MIN(timestamp_sec) AS first_seen_sec, MAX(timestamp_sec) AS last_seen_sec,
                       ROUND(MAX(timestamp_sec) - MIN(timestamp_sec), 3) AS duration_sec,
                       ROUND(AVG(confidence), 4) AS mean_confidence,
                       MAX(confidence) AS peak_confidence,
                       MIN(frame_index) AS first_frame_index,
                       MAX(frame_index) AS last_frame_index
                FROM detections
                WHERE session_id = ?
                GROUP BY track_id, class_name
                ORDER BY track_id
                """,
                (session_id,),
            ).fetchall()
        ]
        all_detections = [
            dict(r) for r in self.conn.execute(
                """
                SELECT frame_index, timestamp_sec, track_id, class_name, confidence,
                       x1, y1, x2, y2
                FROM detections
                WHERE session_id = ?
                ORDER BY timestamp_sec, track_id
                """,
                (session_id,),
            ).fetchall()
        ]
        detection_rows = [
            dict(r) for r in self.conn.execute(
                """
                SELECT frame_index, timestamp_sec, track_id, class_name, confidence,
                       x1, y1, x2, y2
                FROM detections
                WHERE session_id = ? AND class_name IN ('person', 'bicycle')
                ORDER BY frame_index, track_id
                """,
                (session_id,),
            ).fetchall()
        ]
        detections_by_frame: dict[int, list[dict[str, Any]]] = {}
        for detection in detection_rows:
            detections_by_frame.setdefault(int(detection["frame_index"]), []).append(detection)

        cyclist_pair_observations: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for frame_detections in detections_by_frame.values():
            people = [d for d in frame_detections if d["class_name"] == "person"]
            bicycles = [d for d in frame_detections if d["class_name"] == "bicycle"]
            for person in people:
                for bicycle in bicycles:
                    intersection = (
                        max(0.0, min(person["x2"], bicycle["x2"]) - max(person["x1"], bicycle["x1"]))
                        * max(0.0, min(person["y2"], bicycle["y2"]) - max(person["y1"], bicycle["y1"]))
                    )
                    person_area = max(0.0, person["x2"] - person["x1"]) * max(0.0, person["y2"] - person["y1"])
                    bicycle_area = max(0.0, bicycle["x2"] - bicycle["x1"]) * max(0.0, bicycle["y2"] - bicycle["y1"])
                    smaller_area = min(person_area, bicycle_area)
                    if smaller_area and intersection / smaller_area >= 0.5:
                        pair = (int(person["track_id"]), int(bicycle["track_id"]))
                        cyclist_pair_observations.setdefault(pair, []).append({
                            "timestamp_sec": person["timestamp_sec"],
                            "person_confidence": person["confidence"],
                            "bicycle_confidence": bicycle["confidence"],
                        })
        cyclist_candidates = [
            {
                "person_track_id": person_track_id,
                "bicycle_track_id": bicycle_track_id,
                "observations": len(observations),
                "first_seen_sec": min(item["timestamp_sec"] for item in observations),
                "last_seen_sec": max(item["timestamp_sec"] for item in observations),
            }
            for (person_track_id, bicycle_track_id), observations in sorted(cyclist_pair_observations.items())
        ]
        return {
            "session": dict(sess_row) if sess_row else None,
            "events": events,
            "captions": captions,
            "class_counts": class_counts,
            "frames": frames,
            "track_summaries": track_summaries,
            "all_detections": all_detections,
            "cyclist_candidates": cyclist_candidates,
        }

    def get_latest_session_id(self) -> str | None:
        row = self.conn.execute(
            "SELECT session_id FROM sessions ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        return str(row["session_id"]) if row else None

    def get_detection_activity(self, session_id: str) -> list[dict[str, Any]]:
        return [
            dict(row) for row in self.conn.execute(
                """
                SELECT f.frame_index, f.timestamp_sec, f.telemetry_status, f.caption,
                       COUNT(d.id) AS detection_count,
                       GROUP_CONCAT(
                           d.class_name || ' Track ' || d.track_id || ' (' ||
                           CAST(ROUND(d.confidence * 100) AS INTEGER) || '%)',
                           ', '
                       ) AS objects
                FROM frames AS f
                LEFT JOIN detections AS d
                    ON d.session_id = f.session_id AND d.frame_index = f.frame_index
                WHERE f.session_id = ?
                GROUP BY f.frame_index, f.timestamp_sec, f.telemetry_status, f.caption
                ORDER BY f.timestamp_sec, f.frame_index
                """,
                (session_id,),
            ).fetchall()
        ]

    def search_captions(
        self,
        session_id: str,
        query: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        if start_sec is not None and end_sec is not None and start_sec > end_sec:
            raise ValueError("Start time must be less than or equal to end time")
        conditions = ["session_id = ?", "caption != ''"]
        params: list[Any] = [session_id]
        if query and query.strip():
            conditions.append("LOWER(caption) LIKE ?")
            params.append(f"%{query.strip().lower()}%")
        if start_sec is not None:
            conditions.append("timestamp_sec >= ?")
            params.append(start_sec)
        if end_sec is not None:
            conditions.append("timestamp_sec <= ?")
            params.append(end_sec)
        params.append(max(1, min(int(limit), 2000)))
        return [
            dict(row) for row in self.conn.execute(
                f"""
                SELECT frame_index, timestamp_sec, caption, telemetry_status
                FROM frames
                WHERE {' AND '.join(conditions)}
                ORDER BY timestamp_sec, frame_index
                LIMIT ?
                """,
                params,
            ).fetchall()
        ]

    def search_detections(
        self,
        session_id: str,
        class_name: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        if start_sec is not None and end_sec is not None and start_sec > end_sec:
            raise ValueError("Start time must be less than or equal to end time")

        conditions = ["session_id = ?"]
        params: list[Any] = [session_id]
        if class_name:
            conditions.append("LOWER(class_name) = ?")
            params.append(class_name.strip().lower())
        if start_sec is not None:
            conditions.append("timestamp_sec >= ?")
            params.append(start_sec)
        if end_sec is not None:
            conditions.append("timestamp_sec <= ?")
            params.append(end_sec)
        params.append(max(1, min(int(limit), 5000)))
        query = f"""
            SELECT frame_index, timestamp_sec, track_id, class_name, confidence,
                   x1, y1, x2, y2
            FROM detections
            WHERE {' AND '.join(conditions)}
            ORDER BY timestamp_sec, frame_index, track_id
            LIMIT ?
        """
        return [
            dict(row) for row in self.conn.execute(query, params).fetchall()
        ]

    def close(self) -> None:
        self.flush()
        self.conn.close()