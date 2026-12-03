import json
import hashlib
import math
import os
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import shutil
import socket
import sqlite3
from contextlib import asynccontextmanager
from threading import Lock
from typing import Any, AsyncGenerator
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
import cv2
import uvicorn

from analyst import SecurityAnalyst
from config import get_config
from ingestion import create_session_id
from main import build_activity_log, build_alert_summary, print_session_output, run_pipeline
from storage import DroneGuardStorage

cfg = get_config()
_run_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="droneguard-analysis")
_run_jobs: dict[str, Future[dict[str, Any]]] = {}
_run_jobs_lock = Lock()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    mark_interrupted_runs()
    yield


app = FastAPI(title="DroneGuard Security Analyst App", lifespan=lifespan)

outputs_root = cfg.storage.db_path.parent
outputs_root.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(outputs_root)), name="outputs")


def _to_web_path(local_path: str | None) -> str | None:
    if not local_path:
        return None
    p = Path(local_path).resolve()
    root_resolved = outputs_root.resolve()
    try:
        rel = p.relative_to(root_resolved).as_posix()
        return f"/outputs/{rel}"
    except ValueError:
        return None


def _open_store() -> DroneGuardStorage:
    store = DroneGuardStorage(
        db_path=cfg.storage.db_path,
        wal_mode=cfg.storage.wal_mode,
        batch_size=cfg.storage.batch_size,
    )
    store.conn.row_factory = sqlite3.Row
    return store


def _run_analysis_job(
    run_cfg: Any,
    session_id: str,
    video_path: Path | None,
    telemetry_path: Path | None,
) -> dict[str, Any]:
    result = run_pipeline(
        cfg=run_cfg,
        session_id=session_id,
        video_path=video_path,
        telemetry_path=telemetry_path,
    )
    print_session_output(result)
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reusable_session_settings(run_cfg: Any) -> dict[str, Any]:
    return {
        "confidence_thresholds": run_cfg.vision.class_conf_thresholds,
        "configured_zones": {
            "main_gate_zone": bool(run_cfg.rules.main_gate_zone),
            "restricted_zone": bool(run_cfg.rules.restricted_zone),
        },
        "rule_thresholds": {
            "loiter_min_sec": run_cfg.rules.loiter_min_sec,
            "loiter_min_obs": run_cfg.rules.loiter_min_obs,
            "stopped_vehicle_min_sec": run_cfg.rules.stopped_vehicle_min_sec,
            "stopped_vehicle_max_disp_px": run_cfg.rules.stopped_vehicle_max_disp_px,
            "multi_person_min_sec": run_cfg.rules.multi_person_min_sec,
        },
    }


def _find_reusable_session(
    video_path: Path,
    telemetry_path: Path,
    run_cfg: Any,
) -> str | None:
    video_size = video_path.stat().st_size
    telemetry_size = telemetry_path.stat().st_size
    video_hash = _sha256_file(video_path)
    telemetry_hash = _sha256_file(telemetry_path)
    required_settings = _reusable_session_settings(run_cfg)
    store = _open_store()
    try:
        rows = store.conn.execute(
            """
            SELECT session_id, video_path, telemetry_path, metrics_json
            FROM sessions
            WHERE status = 'COMPLETED'
            ORDER BY rowid DESC
            LIMIT 100
            """
        ).fetchall()
        for row in rows:
            previous_video = Path(row["video_path"])
            previous_telemetry = Path(row["telemetry_path"])
            if not previous_video.is_file() or not previous_telemetry.is_file():
                continue
            if previous_video.stat().st_size != video_size or previous_telemetry.stat().st_size != telemetry_size:
                continue
            if _sha256_file(previous_video) != video_hash:
                continue
            if _sha256_file(previous_telemetry) != telemetry_hash:
                continue

            try:
                metrics = json.loads(row["metrics_json"] or "{}")
            except json.JSONDecodeError:
                continue
            if any(metrics.get(key) != value for key, value in required_settings.items()):
                continue

            video_metadata = metrics.get("video_metadata") or {}
            duration_sec = video_metadata.get("duration_sec")
            if not isinstance(duration_sec, (int, float)):
                continue
            required_frames = min(
                int(run_cfg.video.max_frames),
                max(1, math.ceil(float(duration_sec) * float(run_cfg.video.target_fps))),
            )
            if int(metrics.get("sampled_frames", 0)) < required_frames:
                continue
            if run_cfg.caption.enabled and int(metrics.get("blip_caption_calls", 0)) == 0:
                continue

            reports = metrics.get("reports") or {}
            artifacts = [metrics.get("annotated_video"), *reports.values()]
            if not artifacts or any(not path or not Path(path).is_file() for path in artifacts):
                continue
            return str(row["session_id"])
        return None
    finally:
        store.close()


def mark_interrupted_runs() -> None:
    store = _open_store()
    try:
        interrupted = store.conn.execute(
            "SELECT session_id FROM sessions WHERE status = 'RUNNING'"
        ).fetchall()
        for row in interrupted:
            store.conn.execute(
                """
                UPDATE sessions
                SET status = 'FAILED',
                    summary_text = ?,
                    metrics_json = ?
                WHERE session_id = ? AND status = 'RUNNING'
                """,
                (
                    "Analysis was interrupted when the server stopped. Start a new run to retry.",
                    json.dumps({"error": "Analysis was interrupted when the server stopped."}),
                    row["session_id"],
                ),
            )
        store.conn.commit()
    finally:
        store.close()


def _ensure_session_frame_images(
    video_path: str | None,
    session_id: str,
    frames: list[dict[str, Any]],
) -> Path:
    frames_root = cfg.storage.frames_dir.resolve()
    session_frames_dir = (frames_root / session_id).resolve()
    try:
        session_frames_dir.relative_to(frames_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid session ID") from exc

    missing_rows = [
        row for row in frames
        if not (session_frames_dir / f"frame_{int(row['frame_index']):08d}.jpg").is_file()
    ]
    source_video = Path(video_path) if video_path else None
    if not missing_rows or source_video is None or not source_video.is_file():
        return session_frames_dir

    session_frames_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source_video))
    if not capture.isOpened():
        capture.release()
        raise HTTPException(status_code=500, detail=f"Unable to read stored session video: {source_video}")
    try:
        for row in missing_rows:
            frame_index = int(row["frame_index"])
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            height, width = frame.shape[:2]
            if width > 1280:
                frame = cv2.resize(
                    frame,
                    (1280, round(height * 1280 / width)),
                    interpolation=cv2.INTER_AREA,
                )
            frame_path = session_frames_dir / f"frame_{frame_index:08d}.jpg"
            if not cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                raise HTTPException(status_code=500, detail=f"Unable to save session frame: {frame_path}")
    finally:
        capture.release()
    return session_frames_dir


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DroneGuard — Security Analyst Console</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #090d16; color: #e2e8f0; }
    .topbar { background: #111827; border-bottom: 1px solid #1f2937; padding: 14px 24px; display: flex; justify-content: space-between; align-items: center; }
    .topbar h1 { margin: 0; font-size: 1.15rem; color: #38bdf8; }
    .topbar nav { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
    .topbar nav a { color: #cbd5e1; text-decoration: none; padding: 6px 10px; border: 1px solid #334155; border-radius: 999px; font-size: .82rem; }
    .topbar nav a:hover { color: #38bdf8; border-color: #0284c7; }
    .topbar-main { display: flex; justify-content: space-between; align-items: center; gap: 16px; }
    .container { max-width: 1280px; margin: 20px auto; padding: 0 20px; display: grid; grid-template-columns: 340px 1fr; gap: 20px; }
    @media (max-width: 900px) { .container { grid-template-columns: 1fr; } }
    .panel { background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 18px; margin-bottom: 16px; }
    .panel[id] { scroll-margin-top: 18px; }
    h2 { margin: 0 0 12px; font-size: 1rem; color: #f8fafc; }
    label { display: block; font-size: 0.82rem; color: #94a3b8; margin: 10px 0 4px; }
    input[type="file"], input[type="number"], input[type="text"], select {
      width: 100%; padding: 9px 10px; border-radius: 8px; border: 1px solid #334155; background: #0b1120; color: #f8fafc;
    }
    button {
      margin-top: 12px; width: 100%; padding: 10px 14px; border: 0; border-radius: 8px;
      background: #0284c7; color: #fff; font-weight: 600; cursor: pointer;
    }
    button:hover:not(:disabled) { background: #0369a1; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    button.secondary { background: #1e293b; border: 1px solid #334155; }
    button.secondary:hover:not(:disabled) { background: #334155; }
    .stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 12px; }
    @media (max-width: 640px) { .stats { grid-template-columns: repeat(2, 1fr); } }
    .stat { background: #0b1120; border: 1px solid #1f2937; border-radius: 8px; padding: 12px; }
    .stat .val { font-size: 1.35rem; font-weight: 700; color: #f8fafc; }
    .stat .lbl { font-size: 0.75rem; color: #94a3b8; }
    .session-buttons { display: grid; gap: 8px; max-height: 360px; overflow-y: auto; margin-top: 12px; }
    button.session-button { margin: 0; width: 100%; text-align: left; background: #0b1120; border: 1px solid #334155; }
    button.session-button.active { border-color: #38bdf8; box-shadow: inset 3px 0 #38bdf8; }
    .session-button small { display: block; color: #94a3b8; font-weight: 400; margin-top: 3px; white-space: normal; }
    .alert-item { background: #0b1120; border: 1px solid #334155; border-left: 4px solid #f59e0b; border-radius: 8px; padding: 12px; margin-bottom: 10px; }
    .alert-item.HIGH, .alert-item.CRITICAL { border-left-color: #ef4444; }
    .alert-item.INFO { border-left-color: #0ea5e9; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; background: #f59e0b; color: #090d16; }
    .alert-item.HIGH .badge, .alert-item.CRITICAL .badge { background: #ef4444; color: #fff; }
    .alert-item.INFO .badge { background: #0ea5e9; color: #fff; }
    .alert-item video { width: 100%; max-height: 360px; background: #020617; }
    .muted { color: #94a3b8; font-size: 0.85rem; }
    #chatSection { min-height: 90vh; }
    .chat-box { min-height: 70vh; max-height: 85vh; overflow-y: auto; background: #0b1120; border: 1px solid #1f2937; border-radius: 8px; padding: 12px; margin-bottom: 10px; }
    .msg { margin-bottom: 10px; padding: 8px 10px; border-radius: 8px; white-space: pre-wrap; }
    .msg.user { background: #1e293b; }
    .msg.bot { background: #0f2942; border: 1px solid #0369a1; }
    .chat-answer-section { padding: 8px 0; }
    .chat-answer-section + .chat-answer-section { border-top: 1px solid #1e3a5f; margin-top: 8px; }
    .chat-answer-section h3 { font-size: .82rem; text-transform: uppercase; letter-spacing: .04em; color: #7dd3fc; margin: 0 0 5px; }
    .chat-evidence-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 10px; }
    .chat-evidence { min-width: 0; padding: 9px; border: 1px solid #334155; border-radius: 8px; background: #0b1120; }
    .chat-evidence-image { display: block; width: 100%; max-height: 240px; object-fit: contain; background: #020617; }
    .severity-pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .76rem; font-weight: 700; background: #334155; }
    .severity-pill.HIGH, .severity-pill.CRITICAL { background: #991b1b; color: #fee2e2; }
    .severity-pill.MEDIUM { background: #92400e; color: #ffedd5; }
    .severity-pill.LOW { background: #854d0e; color: #fef3c7; }
    .severity-pill.INFO { background: #075985; color: #e0f2fe; }
    .severity-pill.NONE { background: #334155; color: #e2e8f0; }
    video, img { max-width: 100%; border-radius: 8px; border: 1px solid #334155; margin-top: 8px; }
    .frame-gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 12px; }
    .frame-card { min-width: 0; padding: 8px; border: 1px solid #334155; border-radius: 8px; background: #0b1120; }
    .frame-card img { width: 100%; aspect-ratio: 16 / 9; object-fit: contain; background: #020617; }
    .frame-card p { margin: 4px 0; }
    .evidence-grid, .report-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }
    .evidence-card, .report-card { min-width: 0; padding: 12px; border: 1px solid #334155; border-radius: 8px; background: #0b1120; }
    .demo-alert { border-style: dashed; opacity: .94; }
    .evidence-card img { width: 100%; aspect-ratio: 16 / 9; object-fit: contain; background: #020617; }
    .evidence-card video { width: 100%; max-height: 220px; background: #020617; }
    .report-card a { color: #38bdf8; font-weight: 650; }
    .report-card p { margin: 6px 0; }
    .section-tools { display: flex; gap: 8px; align-items: center; margin: 10px 0; }
    .section-tools input { flex: 1; }
    .status-pill { display: inline-block; border-radius: 999px; padding: 3px 9px; font-size: .75rem; background: #172554; color: #bfdbfe; }
    .empty-state { padding: 16px; border: 1px dashed #334155; border-radius: 8px; color: #94a3b8; }
    .log-list { list-style: none; padding: 0; margin: 0; }
    .log-list { max-height: 260px; overflow-y: auto; padding-left: 20px; }
    .log-list li { margin: 5px 0; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.84rem; }
    .search-results { max-height: 320px; overflow-y: auto; }
    .links a { color: #38bdf8; margin-right: 14px; font-size: 0.9rem; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid #1f2937; }
    th { color: #94a3b8; }
  </style>
</head>
<body>
  <div class="topbar">
    <div class="topbar-main">
      <h1>DroneGuard Security Analyst</h1>
      <span class="muted" id="activeSessionBadge">No session selected</span>
    </div>
    <nav aria-label="Dashboard sections">
      <a href="#overviewSection">Overview</a>
      <a href="#alertsSection">Alerts</a>
      <a href="#evidenceSection">Evidence</a>
      <a href="#activitySection">Activity &amp; Index</a>
      <a href="#telemetrySection">Telemetry</a>
      <a href="#reportsSection">Reports</a>
      <a href="#chatSection">Ask</a>
    </nav>
  </div>

  <div class="container">
    <div>
      <div class="panel" id="runSection">
        <h2>1. Run Drone Analysis</h2>
        <form id="runForm">
          <label>Video File (.mp4 / .avi / .mov — leave empty to use default)</label>
          <input type="file" id="videoFile" accept="video/*" />

          <label>Telemetry File (.csv / .json — leave empty to use default)</label>
          <input type="file" id="telemetryFile" accept=".csv,.json" />

          <label>Sampling FPS</label>
          <input type="number" id="fpsInput" step="0.5" min="0.2" max="10" value="2.0" />
          <label style="display:flex; align-items:center; gap:8px;">
            <input type="checkbox" id="fastModeInput" checked />
            Faster run (recommended: max 1 FPS, skip BLIP captions)
          </label>
          <p class="muted" style="margin:4px 0 0;">Turn this off for denser sampling and BLIP captions; faster mode may miss brief events between sampled frames.</p>

          <button type="submit" id="runBtn">Analyze Video &amp; Telemetry</button>
        </form>
        <div class="muted" id="runStatus" style="margin-top:8px;"></div>
      </div>

      <div class="panel" id="sessionsSection">
        <h2>2. Session Logs</h2>
        <p class="muted">Select a session button to open its summary, alerts, frame index, evidence, and reports.</p>
        <div id="sessionButtons" class="session-buttons"><div class="empty-state">Loading saved sessions...</div></div>
        <button class="secondary" id="refreshBtn">Refresh Sessions</button>
      </div>
    </div>

    <div>
      <div class="panel" id="overviewSection">
        <h2>3. Session Overview &amp; Annotated Video</h2>
        <p id="summaryText" style="font-weight:600; color:#38bdf8; margin:4px 0 10px;">Load or run a session to inspect results.</p>
        <p id="footageSummary" class="muted">Select a session for a measured footage summary.</p>
        <div class="stats">
          <div class="stat"><div class="val" id="mFrames">0</div><div class="lbl">Sampled Frames</div></div>
          <div class="stat"><div class="val" id="mMotion">0</div><div class="lbl">Motion Frames</div></div>
          <div class="stat"><div class="val" id="mStatic">0</div><div class="lbl">Static Frames</div></div>
          <div class="stat"><div class="val" id="mTracks">0</div><div class="lbl">Unique Tracks</div></div>
          <div class="stat"><div class="val" id="mAlerts">0</div><div class="lbl">Security Alerts</div></div>
          <div class="stat"><div class="val" id="mDetectionNotifications">0</div><div class="lbl">Person Notifications</div></div>
          <div class="stat"><div class="val" id="mTelem">0</div><div class="lbl">Telemetry Rows</div></div>
        </div>
        <p class="muted" id="objectCounts"></p>
        <p class="muted" id="captionStatus"></p>
        <div id="videoWrap"></div>
      </div>

      <div class="panel" id="alertsSection">
        <h2>5. Security Alerts</h2>
        <p class="muted">Rule-triggered events only. Informational detections are listed separately below.</p>
        <p id="alertSummary" class="muted">Select a session to load its alert summary.</p>
        <div id="alertsList"><p class="muted">No alerts loaded.</p></div>
        <details style="margin-top:12px;">
          <summary>Preview sample alert cards (illustrations only; not session events)</summary>
          <p class="muted">These examples demonstrate the alert layout. They are never stored, counted, or treated as real detections.</p>
          <div class="alert-item HIGH demo-alert">
            <span class="badge">DEMO · HIGH</span> <strong>restricted_zone_entry</strong>
            <p>Illustration: Track 12 crossed a configured restricted polygon at 00:14.5.</p>
            <p class="muted">A real alert would link the rule, frame, telemetry status, snapshot, and clip. This sample has no attached evidence.</p>
          </div>
          <div class="alert-item MEDIUM demo-alert">
            <span class="badge">DEMO · MEDIUM</span> <strong>loitering</strong>
            <p>Illustration: A person track remained inside a configured zone past the rule duration.</p>
            <p class="muted">A real event requires a configured polygon and qualifying observations; this sample is not a real alert.</p>
          </div>
        </details>
        <details style="margin-top:12px;">
          <summary>Person detection notifications (<span id="notificationCount">0</span>)</summary>
          <div id="notificationsList" style="margin-top:10px;"></div>
        </details>
      </div>

      <div class="panel" id="evidenceSection">
        <h2>6. Evidence Library</h2>
        <p class="muted">Snapshots and playable alert clips are linked to their event and timestamp.</p>
        <div class="evidence-grid" id="evidenceGallery"><div class="empty-state">Select a session to load evidence.</div></div>
      </div>

      <div class="panel" id="activitySection">
        <h2>7. Activity Log &amp; Searchable Index</h2>
        <p class="muted">One activity row per sampled video moment, including moments with no detections. BLIP captions are descriptive text, not confirmed detections.</p>
        <div class="section-tools">
          <input type="search" id="activityFilter" placeholder="Filter log text: person, bicycle, synced, time..." aria-label="Filter activity log" />
          <span class="status-pill" id="activityCount">0 rows</span>
        </div>
        <ol class="log-list" id="activityLog"><li class="muted">Select a session to load its activity.</li></ol>
        <hr style="border-color:#1f2937; margin:18px 0;" />
        <h3 style="font-size:.95rem;">Search detections and caption index</h3>
        <form id="searchForm">
          <label>Object class (exact indexed class, optional)</label>
          <input type="text" id="searchObject" placeholder="truck, person, bicycle..." />
          <label>From video time (seconds, optional)</label>
          <input type="number" id="searchFrom" min="0" step="0.1" />
          <label>To video time (seconds, optional)</label>
          <input type="number" id="searchTo" min="0" step="0.1" />
          <label>BLIP caption contains (optional; captions may be inaccurate)</label>
          <input type="text" id="searchCaption" placeholder="road, person, water..." />
          <button type="submit">Search this session</button>
        </form>
        <p class="muted" id="searchStatus">Search by object class, time range, or BLIP caption. Captions are descriptive text, not object detections.</p>
        <div class="search-results" id="searchResults"></div>
      </div>

      <div class="panel" id="chatSection">
        <h2>10. Ask DroneGuard to Explain</h2>
        <div class="chat-box" id="chatBox">
          <div class="msg bot">Ask me what was detected, whether any suspicious rules triggered, or what telemetry looked like during an event.</div>
        </div>
        <form id="askForm" style="display:flex; gap:8px;">
          <input type="text" id="questionInput" placeholder="e.g., Why did alerts trigger and what was tracked?" required />
          <button type="submit" style="width:140px; margin-top:0;">Explain</button>
        </form>
      </div>

      <div class="panel" id="telemetrySection">
        <h2>9. Frame &amp; Telemetry Log</h2>
        <p class="muted">Aligned values are shown when present; missing telemetry fields remain N/A.</p>
        <div class="section-tools">
          <input type="search" id="telemetryFilter" placeholder="Filter time, sync status, battery, link, caption..." aria-label="Filter telemetry rows" />
          <span class="status-pill" id="telemetryCount">0 rows</span>
        </div>
        <div style="max-height:360px; overflow:auto;">
          <table>
          <thead><tr><th>Frame</th><th>Video time</th><th>Motion</th><th>Detections / tracks</th><th>Telemetry sync</th><th>Telemetry record time</th><th>Sync delta (s)</th><th>Battery (%)</th><th>Altitude (m)</th><th>Speed (m/s)</th><th>Link (%)</th><th>Heading</th><th>Coordinates</th><th>Mission / dock</th><th>Changes</th><th>BLIP caption</th></tr></thead>
            <tbody id="framesBody"></tbody>
          </table>
        </div>
      </div>

      <div class="panel" id="reportsSection">
        <h2>11. Reports &amp; Export</h2>
        <p class="muted">Open the generated visual report or download structured/Markdown outputs for the selected session.</p>
        <div class="report-grid" id="reportCards"><div class="empty-state">Select a session to load reports.</div></div>
      </div>

      <div class="panel" id="framesSection">
        <h2>12. Sampled Video Frames</h2>
        <p class="muted" id="frameGalleryStatus">Select a session to view its saved frames.</p>
        <div class="frame-gallery" id="frameGallery"></div>
      </div>
    </div>
  </div>

<script>
let currentSessionId = null;
let savedSessions = [];
let currentActivityLines = [];
let currentFrameRows = [];

function esc(val) {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

async function readJsonResponse(response, operation) {
  let bodyText;
  try {
    bodyText = await response.text();
  } catch (_) {
    const error = new Error(
      `${operation} response was interrupted before it could be read. The service may have restarted or the connection timed out.`
    );
    error.retryable = true;
    throw error;
  }
  let payload = null;
  if (bodyText.trim()) {
    try {
      payload = JSON.parse(bodyText);
    } catch (_) {
      payload = null;
    }
  }

  const contentType = response.headers.get('content-type') || 'unknown content type';
  const detail = payload?.detail || payload?.error || bodyText.trim().slice(0, 240);
  if (!response.ok) {
    const error = new Error(
      `${operation} failed (HTTP ${response.status}): ${detail || contentType}`
    );
    error.retryable = response.status >= 500;
    throw error;
  }
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    const error = new Error(
      bodyText.trim()
        ? `${operation} returned non-JSON data (HTTP ${response.status}, ${contentType}): ${bodyText.trim().slice(0, 240)}`
        : `${operation} returned an empty response (HTTP ${response.status}). The service may have restarted or the request may have timed out. If this was an upload, refresh the session list before retrying.`
    );
    error.retryable = true;
    throw error;
  }
  return payload;
}

function renderActivityLog() {
  const filter = document.getElementById('activityFilter').value.trim().toLowerCase();
  const matches = currentActivityLines.filter(line => !filter || line.toLowerCase().includes(filter));
  document.getElementById('activityCount').textContent =
    `${matches.length} of ${currentActivityLines.length} rows`;
  document.getElementById('activityLog').innerHTML = matches.length
    ? matches.map(line => `<li>${esc(line)}</li>`).join('')
    : '<li class="empty-state">No indexed log rows match this text.</li>';
}

function renderTelemetryRows() {
  const filter = document.getElementById('telemetryFilter').value.trim().toLowerCase();
  const matches = currentFrameRows.filter(row => {
    let telemetry = {};
    try { telemetry = row.telemetry_json ? JSON.parse(row.telemetry_json) : {}; } catch (_) {}
    const text = [
      row.frame_index, row.timestamp_sec, row.has_motion ? 'motion' : 'static',
      row.telemetry_status, telemetry.battery, telemetry.altitude_m, telemetry.speed_mps,
      telemetry.link_quality, telemetry.heading_deg, telemetry.latitude, telemetry.longitude,
      telemetry.mission_state, telemetry.dock_state, telemetry.timestamp, telemetry.rel_sec,
      ...(telemetry.changes || []), row.caption,
      ...(row.detections || []).map(detection =>
        `${detection.class_name} track ${detection.track_id} ${detection.confidence}`)
    ].join(' ').toLowerCase();
    return !filter || text.includes(filter);
  });
  document.getElementById('telemetryCount').textContent =
    `${matches.length} of ${currentFrameRows.length} rows`;
  document.getElementById('framesBody').innerHTML = matches.map(f => {
    let t = {};
    try { t = f.telemetry_json ? JSON.parse(f.telemetry_json) : {}; } catch (_) {}
    const detectionText = (f.detections || []).length
      ? f.detections.map(detection =>
          `${esc(detection.class_name)} · Track ${esc(detection.track_id)} · ${(Number(detection.confidence) * 100).toFixed(0)}%`
        ).join('<br>')
      : 'No target detections';
    const coordinates = t.latitude != null && t.longitude != null
      ? `${Number(t.latitude).toFixed(6)}, ${Number(t.longitude).toFixed(6)}`
      : 'N/A';
    return `
    <tr>
      <td>${esc(f.frame_index)}${f.frame_image_url ? `<br><a href="${esc(f.frame_image_url)}" target="_blank" rel="noopener">Open frame</a>` : ''}</td>
      <td>${Number(f.timestamp_sec || 0).toFixed(3)}s</td>
      <td>${f.has_motion ? 'YES' : 'no'} (${Number(f.motion_score || 0).toFixed(2)})</td>
      <td>${detectionText}</td>
      <td>${esc(f.telemetry_status || 'N/A')}</td>
      <td>${esc(t.timestamp ?? 'N/A')}</td>
      <td>${f.telemetry_delta_sec == null ? 'N/A' : Number(f.telemetry_delta_sec).toFixed(3)}</td>
      <td>${esc(t.battery ?? 'N/A')}</td>
      <td>${esc(t.altitude_m ?? 'N/A')}</td>
      <td>${esc(t.speed_mps ?? 'N/A')}</td>
      <td>${esc(t.link_quality ?? 'N/A')}</td>
      <td>${esc(t.heading_deg ?? 'N/A')}</td>
      <td>${esc(coordinates)}</td>
      <td>${esc(t.mission_state ?? 'N/A')} / ${esc(t.dock_state ?? 'N/A')}</td>
      <td>${esc((t.changes || []).join('; '))}</td>
      <td>${esc(f.caption || '')}</td>
    </tr>`;
  }).join('') || '<tr><td colspan="16" class="muted">No telemetry rows match this filter.</td></tr>';
}

function resetSessionDetail(message = 'Select a saved session to load its logs and analysis.') {
  currentSessionId = null;
  currentActivityLines = [];
  currentFrameRows = [];
  document.getElementById('activeSessionBadge').textContent = 'No session selected';
  document.getElementById('summaryText').textContent = message;
  document.getElementById('footageSummary').textContent = 'Session metrics will appear here after you select a saved session.';
  for (const id of ['mFrames', 'mMotion', 'mStatic', 'mTracks', 'mAlerts', 'mDetectionNotifications', 'mTelem']) {
    document.getElementById(id).textContent = '0';
  }
  document.getElementById('objectCounts').textContent = '';
  document.getElementById('captionStatus').textContent = '';
  document.getElementById('videoWrap').innerHTML = '<p class="muted">No session selected.</p>';
  document.getElementById('frameGallery').replaceChildren();
  document.getElementById('frameGalleryStatus').textContent = 'Select a session to view its saved frames.';
  document.getElementById('alertsList').innerHTML = '<div class="empty-state">Select a session to load security alerts.</div>';
  document.getElementById('alertSummary').textContent = 'No session selected.';
  document.getElementById('notificationCount').textContent = '0';
  document.getElementById('notificationsList').innerHTML = '<p class="muted">Select a session to load notifications.</p>';
  document.getElementById('evidenceGallery').innerHTML = '<div class="empty-state">Select a session to load evidence.</div>';
  document.getElementById('activityLog').innerHTML = '<li class="muted">Select a session to load its activity.</li>';
  document.getElementById('activityCount').textContent = '0 rows';
  document.getElementById('framesBody').innerHTML = '<tr><td colspan="16" class="muted">Select a session to load frame and telemetry rows.</td></tr>';
  document.getElementById('telemetryCount').textContent = '0 rows';
  document.getElementById('reportCards').innerHTML = '<div class="empty-state">Select a session to load reports.</div>';
  document.getElementById('searchStatus').textContent = 'Select a session before searching its index.';
  document.getElementById('searchResults').replaceChildren();
}

async function loadSessions() {
  let data;
  try {
    const res = await fetch('/api/sessions');
    data = await readJsonResponse(res, 'Loading saved sessions');
  } catch (error) {
    const buttons = document.getElementById('sessionButtons');
    buttons.replaceChildren();
    const notice = document.createElement('div');
    notice.className = 'empty-state';
    notice.textContent = `Unable to load saved sessions: ${error.message}`;
    buttons.appendChild(notice);
    resetSessionDetail('The server did not return session data. Check the service status and try Refresh Sessions.');
    return;
  }
  savedSessions = data.sessions || [];
  const buttons = document.getElementById('sessionButtons');
  buttons.replaceChildren();
  for (const session of savedSessions) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'session-button' + (session.session_id === currentSessionId ? ' active' : '');
    const idText = document.createElement('span');
    idText.textContent = session.session_id;
    const detailText = document.createElement('small');
    const summary = session.summary_text || 'No session summary available.';
    detailText.textContent = `${session.status} · ${summary.slice(0, 110)}${summary.length > 110 ? '…' : ''}`;
    button.append(idText, detailText);
    button.addEventListener('click', () => loadSessionDetail(session.session_id));
    buttons.appendChild(button);
  }
  if (savedSessions.length > 0) {
    const exists = savedSessions.some(session => session.session_id === currentSessionId);
    if (currentSessionId && exists) {
      await loadSessionDetail(currentSessionId);
    } else {
      resetSessionDetail();
    }
  } else {
    buttons.innerHTML = '<div class="empty-state">No saved session logs yet. Run an analysis to create the first session.</div>';
    resetSessionDetail('No saved sessions yet. Run an analysis to create the first session.');
  }
}

async function loadSessionDetail(sid) {
  if (!sid) return;
  currentSessionId = sid;
  document.getElementById('activeSessionBadge').textContent = `Session: ${sid}`;
  document.querySelectorAll('.session-button').forEach(button => {
    button.classList.toggle('active', button.querySelector('span')?.textContent === sid);
  });
  let d;
  try {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}`);
    d = await readJsonResponse(res, 'Loading session details');
  } catch (error) {
    document.getElementById('summaryText').textContent = `Unable to load session details: ${error.message}`;
    return;
  }
  const m = d.metrics || {};

  document.getElementById('summaryText').textContent = d.summary_text || 'No summary available.';
  document.getElementById('mFrames').textContent = m.sampled_frames ?? 0;
  document.getElementById('mMotion').textContent = m.motion_frames_processed ?? 0;
  document.getElementById('mStatic').textContent = m.skipped_static_frames ?? 0;
  document.getElementById('mTracks').textContent = m.unique_tracks ?? 0;
  document.getElementById('mAlerts').textContent = (d.events || []).filter(ev => (ev.severity || '').toUpperCase() !== 'INFO').length;
  document.getElementById('mDetectionNotifications').textContent =
    (d.events || []).filter(ev => (ev.severity || '').toUpperCase() === 'INFO').length;
  document.getElementById('mTelem').textContent = m.telemetry_records_valid ?? 0;
  const videoMeta = m.video_metadata || {};
  const frameRows = d.frames || [];
  const firstFrameTime = frameRows.length ? Number(frameRows[0].timestamp_sec || 0) : 0;
  const lastFrameTime = frameRows.length ? Number(frameRows[frameRows.length - 1].timestamp_sec || 0) : 0;
  const telemetryStates = Object.entries(m.telemetry_status_counts || {})
    .map(([state, count]) => `${state}: ${count}`).join(', ') || 'no telemetry status counts';
  document.getElementById('footageSummary').textContent =
    `Source duration: ${Number(videoMeta.duration_sec || 0).toFixed(1)}s · ` +
    `sampled timeline: ${firstFrameTime.toFixed(1)}–${lastFrameTime.toFixed(1)}s · ` +
    `${frameRows.length} saved sampled frames · ` +
    `${d.class_counts?.reduce((sum, item) => sum + Number(item.count || 0), 0) || 0} detector observations · ` +
    `${(d.events || []).filter(event => (event.severity || '').toUpperCase() !== 'INFO').length} rule alert(s) · ` +
    `telemetry sync: ${telemetryStates}.`;
  document.getElementById('objectCounts').textContent = (d.class_counts || []).length
    ? 'Objects: ' + d.class_counts.map(c => `${c.class_name}: ${c.unique_tracks} track(s), ${c.count} detections`).join(' | ')
    : 'No configured target objects detected.';
  if ((d.cyclist_candidates || []).length) {
    document.getElementById('objectCounts').textContent +=
      ` | Possible person/bicycle overlap pairs: ${d.cyclist_candidates.length} (not identity-confirmed)`;
  }
  document.getElementById('captionStatus').textContent = m.caption_error
    ? `BLIP captioning warning: ${m.caption_error}`
    : `BLIP captions generated: ${m.blip_caption_calls ?? 0}`;
  if (m.confidence_thresholds) {
    document.getElementById('captionStatus').textContent +=
      ` · Confidence thresholds: ${Object.entries(m.confidence_thresholds).map(([name, value]) => `${name} ${Number(value).toFixed(2)}`).join(', ')}`;
  } else {
    document.getElementById('captionStatus').textContent +=
      ' · This saved session predates class-specific confidence filtering; re-run the video to apply updated thresholds.';
  }

  const reports = [
    { label: 'Visual report', url: d.html_report_url, detail: 'Open the standalone summary, metrics, and alert cards.' },
    { label: 'Markdown report', url: d.md_report_url, detail: 'Download or read the portable text report.' },
    { label: 'JSON report', url: d.json_report_url, detail: 'Download structured session data and metrics.' },
  ].filter(report => report.url);
  document.getElementById('reportCards').innerHTML = reports.length
    ? reports.map(report => `<div class="report-card"><a href="${esc(report.url)}" target="_blank" rel="noopener">${esc(report.label)}</a><p class="muted">${esc(report.detail)}</p></div>`).join('')
    : '<div class="empty-state">No report files are available for this session yet.</div>';

  const vidWrap = document.getElementById('videoWrap');
  vidWrap.innerHTML = d.annotated_video_url
    ? `<video controls src="${esc(d.annotated_video_url)}"></video>`
    : `<p class="muted">No annotated video generated for this session.</p>`;

  const gallery = document.getElementById('frameGallery');
  const imageFrames = (d.frames || []).filter(f => f.frame_image_url);
  gallery.innerHTML = imageFrames.map(f => `
    <a class="frame-card" href="${esc(f.frame_image_url)}" target="_blank" rel="noopener">
      <img loading="lazy" src="${esc(f.frame_image_url)}" alt="Sampled frame at ${Number(f.timestamp_sec || 0).toFixed(1)} seconds" />
      <p><strong>Frame ${esc(f.frame_index)}</strong> · ${Number(f.timestamp_sec || 0).toFixed(1)}s</p>
      <p class="muted">${f.has_motion ? 'Motion' : 'Static'} · Score ${Number(f.motion_score || 0).toFixed(2)} · ${esc(f.telemetry_status || 'N/A')}</p>
    </a>
  `).join('');
  document.getElementById('frameGalleryStatus').textContent = imageFrames.length
    ? `Showing ${imageFrames.length} saved sampled frame(s). Click any frame to open it full size.`
    : 'No frame images are available for this session.';

  const alertsEl = document.getElementById('alertsList');
  document.getElementById('alertSummary').textContent =
    d.alert_summary || m.alert_summary || 'No alert summary available.';
  const securityAlerts = (d.events || []).filter(ev => (ev.severity || '').toUpperCase() !== 'INFO');
  const notifications = (d.events || []).filter(ev => (ev.severity || '').toUpperCase() === 'INFO');
  if (securityAlerts.length === 0) {
    alertsEl.innerHTML = `<div class="empty-state">${esc(d.alert_summary || 'No security-rule alerts were recorded.')}</div>`;
  } else {
    alertsEl.innerHTML = securityAlerts.map(ev => `
      <div class="alert-item ${esc(ev.severity || '')}">
        <div>
          <span class="badge">${esc(ev.severity || 'ALERT')}</span>
          <strong>${esc(ev.event_type)}</strong>
          <span class="muted">@ ${esc(ev.timestamp_sec)}s | Track ${esc(ev.track_id ?? 'N/A')} | Zone: ${esc(ev.zone_name || 'N/A')}</span>
        </div>
        <p style="margin:6px 0;">${esc(ev.reason || '')}</p>
        <div class="muted">Telemetry: ${esc(ev.telemetry_status || 'N/A')} | ${esc(ev.telemetry_context || 'No aligned telemetry values')} | Scene: ${esc(ev.caption || 'N/A')}</div>
        ${ev.evidence_clip_url ? `<video controls preload="metadata" src="${esc(ev.evidence_clip_url)}"></video>` : ''}
        ${ev.evidence_url ? `<img src="${esc(ev.evidence_url)}" alt="Evidence snapshot" />` : ''}
      </div>
    `).join('');
  }
  document.getElementById('notificationCount').textContent = notifications.length;
  document.getElementById('notificationsList').innerHTML = notifications.length
    ? notifications.map(ev => `
      <div class="alert-item INFO">
        <span class="badge">INFO</span> <strong>${esc(ev.event_type)}</strong>
        <span class="muted">@ ${Number(ev.timestamp_sec || 0).toFixed(1)}s · Track ${esc(ev.track_id ?? 'N/A')}</span>
        <p>${esc(ev.reason || '')}</p>
        ${ev.evidence_url ? `<a href="${esc(ev.evidence_url)}" target="_blank" rel="noopener">Open detection snapshot</a>` : ''}
      </div>
    `).join('')
    : '<p class="muted">No informational person detections were recorded.</p>';

  const evidenceItems = (d.events || []).filter(ev => ev.evidence_url || ev.evidence_clip_url);
  document.getElementById('evidenceGallery').innerHTML = evidenceItems.length
    ? evidenceItems.map(ev => `
      <article class="evidence-card">
        <span class="badge">${esc(ev.severity || 'EVIDENCE')}</span>
        <strong>${esc(ev.event_type)}</strong>
        <p class="muted">${Number(ev.timestamp_sec || 0).toFixed(1)}s · Track ${esc(ev.track_id ?? 'N/A')} · ${esc(ev.reason || '')}</p>
        ${ev.evidence_url ? `<a href="${esc(ev.evidence_url)}" target="_blank" rel="noopener"><img loading="lazy" src="${esc(ev.evidence_url)}" alt="Snapshot for ${esc(ev.event_type)} at ${Number(ev.timestamp_sec || 0).toFixed(1)} seconds"></a>` : '<p class="muted">No snapshot available.</p>'}
        ${ev.evidence_clip_url ? `<video controls preload="metadata" src="${esc(ev.evidence_clip_url)}"></video><p><a href="${esc(ev.evidence_clip_url)}" download>Download evidence clip</a></p>` : ''}
      </article>
    `).join('')
    : '<div class="empty-state">No evidence snapshots or alert clips were saved for this session.</div>';

  currentActivityLines = d.activity_log || [];
  renderActivityLog();
  currentFrameRows = d.frames || [];
  renderTelemetryRows();
}

document.getElementById('refreshBtn').addEventListener('click', loadSessions);
document.getElementById('activityFilter').addEventListener('input', renderActivityLog);
document.getElementById('telemetryFilter').addEventListener('input', renderTelemetryRows);

document.getElementById('searchForm').addEventListener('submit', async e => {
  e.preventDefault();
  if (!currentSessionId) {
    document.getElementById('searchStatus').textContent = 'Select a session before searching its index.';
    return;
  }
  const status = document.getElementById('searchStatus');
  const results = document.getElementById('searchResults');
  const params = new URLSearchParams({ session_id: currentSessionId });
  const objectName = document.getElementById('searchObject').value.trim();
  const fromTime = document.getElementById('searchFrom').value;
  const toTime = document.getElementById('searchTo').value;
  const captionQuery = document.getElementById('searchCaption').value.trim();
  if (objectName) params.set('class_name', objectName);
  if (fromTime) params.set('start_sec', fromTime);
  if (toTime) params.set('end_sec', toTime);
  if (captionQuery) params.set('caption_query', captionQuery);
  status.textContent = 'Searching indexed detections...';
  results.innerHTML = '';
  try {
    const data = await readJsonResponse(
      await fetch(`/api/search?${params.toString()}`),
      'Searching indexed detections'
    );
    status.textContent =
      `Found ${data.matches.length} detection(s) and ${data.caption_matches.length} BLIP caption match(es)` +
      `${data.truncated ? ' (showing the first 500 detections)' : ''}.`;
    results.innerHTML = data.matches.length ? `
      <table>
        <thead><tr><th>Video time</th><th>Class</th><th>Track ID</th><th>Confidence</th><th>Source frame</th><th>Box (x1,y1,x2,y2 px)</th></tr></thead>
        <tbody>${data.matches.map(match => `
          <tr>
            <td>${Number(match.timestamp_sec).toFixed(3)}s</td>
            <td>${esc(match.class_name)}</td>
            <td>${esc(match.track_id)}</td>
            <td>${(Number(match.confidence) * 100).toFixed(1)}%</td>
            <td>${match.frame_image_url ? `<a href="${esc(match.frame_image_url)}" target="_blank" rel="noopener">Frame ${esc(match.frame_index)}</a>` : esc(match.frame_index)}</td>
            <td>[${match.bbox_xyxy.map(value => Number(value).toFixed(1)).join(', ')}]</td>
          </tr>
        `).join('')}</tbody>
      </table>` : '<p class="muted">No detections matched that object/time filter.</p>';
    if (data.caption_matches.length) {
      results.innerHTML += `<h3>BLIP caption index</h3><ul>${data.caption_matches.map(match => `
        <li>[${Number(match.timestamp_sec).toFixed(3)}s · ${esc(match.telemetry_status)}] ${esc(match.caption)}
          ${match.frame_image_url ? ` — <a href="${esc(match.frame_image_url)}" target="_blank">Open frame ${esc(match.frame_index)}</a>` : ''}
        </li>`).join('')}</ul>`;
    }
  } catch (error) {
    status.textContent = `Search error: ${error.message}`;
  }
});

document.getElementById('runForm').addEventListener('submit', async e => {
  e.preventDefault();
  const btn = document.getElementById('runBtn');
  const status = document.getElementById('runStatus');
  btn.disabled = true;
  status.textContent = 'Uploading files and starting the analysis...';

  const fd = new FormData();
  const vFile = document.getElementById('videoFile').files[0];
  const tFile = document.getElementById('telemetryFile').files[0];
  const fps = document.getElementById('fpsInput').value;
  const fast = document.getElementById('fastModeInput').checked;
  if (vFile) fd.append('video', vFile);
  if (tFile) fd.append('telemetry', tFile);
  if (fps) fd.append('fps', fps);
  fd.append('fast', String(fast));

  try {
    let res;
    try {
      res = await fetch('/api/run', { method: 'POST', body: fd });
    } catch (_) {
      throw new Error(
        'Could not reach the server while uploading. Check the Render service logs and refresh the session list before retrying, in case the upload was accepted.'
      );
    }
    const queued = await readJsonResponse(res, 'Starting analysis');
    if (!queued.session_id || !queued.status_url) {
      throw new Error('The server accepted the request but did not return a session ID and status URL.');
    }
    if (queued.reused) {
      currentSessionId = queued.session_id;
      await loadSessions();
      status.textContent =
        `Loaded existing analysis ${queued.session_id} for identical video and telemetry. ` +
        'No video inference was needed.';
      return;
    }
    const hostedProfileNote = queued.profile === 'render-safe'
      ? ' Hosted profile: max 1 FPS, 640 px inference, captions off to protect service memory.'
      : '';
    status.textContent = `Analysis ${queued.session_id} started. The app remains available while it processes the video...${hostedProfileNote}`;
    let data = null;
    let consecutivePollFailures = 0;
    while (true) {
      await new Promise(resolve => setTimeout(resolve, 2500));
      let progress;
      try {
        const progressResponse = await fetch(queued.status_url, { cache: 'no-store' });
        progress = await readJsonResponse(progressResponse, 'Checking analysis progress');
        consecutivePollFailures = 0;
      } catch (error) {
        if (!error.retryable && !(error instanceof TypeError)) throw error;
        consecutivePollFailures += 1;
        if (consecutivePollFailures >= 20) {
          throw new Error(
            `Lost contact with the server while checking session ${queued.session_id}. ` +
            'Refresh the session list before retrying, and check the Render logs for a restart or memory error.'
          );
        }
        status.textContent =
          `Temporarily unable to read progress for ${queued.session_id}; reconnecting ` +
          `(${consecutivePollFailures}/20). The session may still be processing.`;
        continue;
      }
      if (progress.status === 'FAILED') {
        throw new Error(progress.error || progress.summary || 'Analysis failed. Check the session status for details.');
      }
      if (progress.status === 'COMPLETED') {
        data = progress;
        break;
      }
      status.textContent =
        `Analyzing ${queued.session_id}: ${progress.frames_processed ?? 0} frames saved, ` +
        `${progress.detections ?? 0} detections, ${progress.security_alerts ?? 0} security alerts. ` +
        'The server remains available while processing.';
    }
    currentSessionId = queued.session_id;
    await loadSessions();
    status.textContent =
      `Completed ${queued.session_id}: ${data.metrics?.sampled_frames ?? data.frames_processed ?? 0} sampled frames, ` +
      `${data.detections ?? 0} detections, and ${data.security_alerts ?? 0} security alert(s). ` +
      'Session results are loaded below.';
  } catch (err) {
    status.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

document.getElementById('askForm').addEventListener('submit', async e => {
  e.preventDefault();
  const input = document.getElementById('questionInput');
  const q = input.value.trim();
  if (!q) return;
  const box = document.getElementById('chatBox');
  if (!currentSessionId) {
    const notice = document.createElement('div');
    notice.className = 'msg bot';
    notice.textContent = 'Select a saved session before asking about its detections or evidence.';
    box.appendChild(notice);
    box.scrollTop = box.scrollHeight;
    return;
  }

  const userDiv = document.createElement('div');
  userDiv.className = 'msg user';
  userDiv.innerHTML = `<strong>You:</strong> ${esc(q)}`;
  box.appendChild(userDiv);
  input.value = '';

  const botDiv = document.createElement('div');
  botDiv.className = 'msg bot';
  box.appendChild(botDiv);
  botDiv.innerHTML = '<strong>DroneGuard:</strong> Checking the selected session records...';
  try {
    const data = await readJsonResponse(
      await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: currentSessionId, question: q }),
      }),
      'Answering question'
    );
    const sections = data.response_sections || {};
    const responseEvidence = sections.evidence || data.evidence || [];
    const evidenceHtml = responseEvidence.length
      ? `<div class="chat-evidence-grid">${responseEvidence.map(item => `
        <div class="chat-evidence">
          <strong>${esc(item.label || item.source || 'Session evidence')}</strong>
          ${(item.image_url || item.snapshot_url || (item.source === 'blip_caption' && item.frame_url))
            ? `<img class="chat-evidence-image" loading="lazy" src="${esc(item.image_url || item.snapshot_url || item.frame_url)}" alt="${esc(item.label || 'Selected session evidence')}" />`
            : ''}
          ${item.snapshot_url ? `<a href="${esc(item.snapshot_url)}" target="_blank" rel="noopener">Open snapshot</a>` : ''}
          ${item.clip_url ? `<video controls preload="metadata" src="${esc(item.clip_url)}"></video>` : ''}
          ${item.frame_url ? `<a href="${esc(item.frame_url)}" target="_blank" rel="noopener">Open frame ${esc(item.frame_index ?? '')} at ${Number(item.timestamp_sec || 0).toFixed(3)}s</a>` : ''}
          ${item.caption ? `<p class="muted">BLIP generated caption (not detector confirmation): ${esc(item.caption)}</p>` : ''}
          ${item.confidence != null ? `<p class="muted">Detector confidence: ${(Number(item.confidence) * 100).toFixed(1)}% · Track ${esc(item.track_id)} · Box [${(item.bbox_xyxy || []).map(value => Number(value).toFixed(1)).join(', ')}] px</p>` : ''}
        </div>
      `).join('')}</div>`
      : '<p class="muted">No specific frame or alert evidence was retrieved for this answer.</p>';
    const severity = sections.severity || { level: 'NONE', label: 'No linked rule alert' };
    const explanation = sections.answer || data.answer || 'No answer returned.';
    botDiv.innerHTML = `
      <strong>DroneGuard · ${esc(data.session_id || currentSessionId)}</strong>
      <section class="chat-answer-section"><h3>Answer</h3><div>${esc(explanation)}</div></section>
      <section class="chat-answer-section"><h3>Evidence</h3>${evidenceHtml}</section>
      <section class="chat-answer-section"><h3>Severity</h3>
        <span class="severity-pill ${esc(severity.level || 'NONE')}">${esc(severity.level || 'NONE')}</span>
        <span>${esc(severity.label || 'No linked rule alert')}</span>
      </section>`;
  } catch (error) {
    botDiv.innerHTML = `<strong>DroneGuard:</strong> ${esc(error.message)}`;
  }
  box.scrollTop = box.scrollHeight;
});

loadSessions();
</script>
</body>
</html>"""


@app.get("/api/sessions")
def list_sessions(limit: int = 25) -> dict[str, Any]:
    store = _open_store()
    try:
        rows = store.conn.execute(
            "SELECT session_id, status, summary_text FROM sessions ORDER BY rowid DESC LIMIT ?",
            (max(1, min(int(limit), 100)),),
        ).fetchall()
        return {"sessions": [dict(r) for r in rows]}
    finally:
        store.close()


@app.get("/health")
def health() -> dict[str, str]:
    store = _open_store()
    try:
        store.conn.execute("SELECT 1").fetchone()
        return {"status": "ok", "storage": "ready"}
    finally:
        store.close()


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    store = _open_store()
    try:
        s_row = store.conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if not s_row:
            raise HTTPException(status_code=404, detail="Session not found")

        ev_rows = store.conn.execute(
            "SELECT * FROM events WHERE session_id = ? ORDER BY timestamp_sec ASC", (session_id,)
        ).fetchall()
        fr_rows = store.conn.execute(
            "SELECT * FROM frames WHERE session_id = ? ORDER BY frame_index ASC", (session_id,)
        ).fetchall()
        frame_records = [dict(r) for r in fr_rows]
        detection_rows = store.conn.execute(
            """
            SELECT frame_index, timestamp_sec, track_id, class_name, confidence,
                   x1, y1, x2, y2
            FROM detections
            WHERE session_id = ?
            ORDER BY frame_index, track_id
            """,
            (session_id,),
        ).fetchall()
        detections_by_frame: dict[int, list[dict[str, Any]]] = {}
        for detection_row in detection_rows:
            detection = dict(detection_row)
            detections_by_frame.setdefault(int(detection["frame_index"]), []).append(detection)
        for frame in frame_records:
            frame["detections"] = detections_by_frame.get(int(frame["frame_index"]), [])
        frame_images_dir = _ensure_session_frame_images(
            s_row["video_path"],
            session_id,
            frame_records,
        )
        for frame in frame_records:
            frame_path = frame_images_dir / f"frame_{int(frame['frame_index']):08d}.jpg"
            frame["frame_image_url"] = _to_web_path(str(frame_path)) if frame_path.is_file() else None
        class_rows = store.conn.execute(
            """
            SELECT class_name, COUNT(*) AS count, COUNT(DISTINCT track_id) AS unique_tracks
            FROM detections WHERE session_id = ? GROUP BY class_name ORDER BY class_name
            """,
            (session_id,),
        ).fetchall()
        cyclist_candidates = store.get_session_evidence(session_id)["cyclist_candidates"]

        metrics = json.loads(s_row["metrics_json"] or "{}")
        reports = metrics.get("reports") or {}
        event_clips = metrics.get("event_clips") or {}
        events = []
        for r in ev_rows:
            d = dict(r)
            d["evidence_url"] = _to_web_path(d.get("evidence_path"))
            d["evidence_clip_path"] = event_clips.get(d["event_id"])
            d["evidence_clip_url"] = _to_web_path(d["evidence_clip_path"])
            telemetry = json.loads(d.get("telemetry_json") or "{}")
            d["telemetry_context"] = "; ".join(
                f"{key}={telemetry[key]}"
                for key in ("battery", "altitude_m", "speed_mps", "link_quality", "mission_state", "dock_state")
                if telemetry.get(key) is not None
            )
            events.append(d)

        return {
            "session_id": s_row["session_id"],
            "status": s_row["status"],
            "summary_text": s_row["summary_text"],
            "metrics": metrics,
            "alert_summary": metrics.get("alert_summary") or build_alert_summary(
                [dict(row) for row in ev_rows],
                cfg.rules,
            ),
            "annotated_video_url": _to_web_path(metrics.get("annotated_video")),
            "html_report_url": _to_web_path(reports.get("html_report")),
            "md_report_url": _to_web_path(reports.get("md_report")),
            "json_report_url": _to_web_path(reports.get("json_report")),
            "events": events,
            "activity_log": build_activity_log(store.get_detection_activity(session_id), events),
            "frames": frame_records,
            "frame_images_count": sum(1 for frame in frame_records if frame["frame_image_url"]),
            "class_counts": [dict(r) for r in class_rows],
            "cyclist_candidates": cyclist_candidates,
        }
    finally:
        store.close()


@app.get("/api/search")
def search_detections(
    session_id: str,
    class_name: str | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    caption_query: str | None = None,
) -> dict[str, Any]:
    if (start_sec is not None and start_sec < 0) or (end_sec is not None and end_sec < 0):
        raise HTTPException(status_code=400, detail="Video times must be zero or greater")
    store = _open_store()
    try:
        if not store.conn.execute(
            "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone():
            raise HTTPException(status_code=404, detail="Session not found")
        try:
            matches = store.search_detections(session_id, class_name, start_sec, end_sec, limit=501)
            caption_matches = store.search_captions(
                session_id,
                query=caption_query,
                start_sec=start_sec,
                end_sec=end_sec,
                limit=200,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        frame_dir = cfg.storage.frames_dir / session_id
        truncated = len(matches) > 500
        matches = matches[:500]
        for match in matches:
            image_path = frame_dir / f"frame_{int(match['frame_index']):08d}.jpg"
            match["frame_image_url"] = _to_web_path(str(image_path)) if image_path.is_file() else None
            match["bbox_xyxy"] = [
                match.pop("x1"),
                match.pop("y1"),
                match.pop("x2"),
                match.pop("y2"),
            ]
            match["index_text"] = (
                f"{match['class_name']} Track {match['track_id']} "
                f"at {float(match['timestamp_sec']):.3f}s "
                f"({float(match['confidence']):.0%}), frame {match['frame_index']}"
            )
        for caption in caption_matches:
            image_path = frame_dir / f"frame_{int(caption['frame_index']):08d}.jpg"
            caption["frame_image_url"] = _to_web_path(str(image_path)) if image_path.is_file() else None
        return {
            "session_id": session_id,
            "matches": matches,
            "caption_matches": caption_matches,
            "truncated": truncated,
        }
    finally:
        store.close()


@app.post("/api/run", status_code=status.HTTP_202_ACCEPTED)
def api_run(
    video: UploadFile | None = File(default=None),
    telemetry: UploadFile | None = File(default=None),
    fps: float | None = Form(default=None),
    fast: bool = Form(default=False),
) -> dict[str, Any]:
    if fps is not None and not 0.2 <= fps <= 10:
        raise HTTPException(status_code=400, detail="Sampling FPS must be between 0.2 and 10")
    with _run_jobs_lock:
        active_session = next(
            (session_id for session_id, future in _run_jobs.items() if not future.done()),
            None,
        )
        if active_session is not None:
            raise HTTPException(
                status_code=409,
                detail=f"Analysis {active_session} is still running. Wait for it to finish before starting another run.",
            )

        run_cfg = get_config()
        hosted_render = bool(os.environ.get("RENDER") or os.environ.get("PORT"))
        if fps is not None:
            run_cfg.video.target_fps = fps
        # Render web instances often have much less memory than a local workstation.
        # Avoid loading the large BLIP model alongside YOLO and cap inference cost.
        use_fast_profile = fast or hosted_render
        if use_fast_profile:
            run_cfg.video.target_fps = min(run_cfg.video.target_fps, 1.0)
            run_cfg.caption.enabled = False
            run_cfg.video.fast_mode = True
            run_cfg.vision.imgsz = min(run_cfg.vision.imgsz, 640)

        upload_dir = outputs_root / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        video_path: Path | None = None
        telemetry_path: Path | None = None

        if video is not None and video.filename:
            safe_video_name = Path(video.filename).name
            video_path = upload_dir / f"{uuid4().hex}_{safe_video_name}"
            with video_path.open("wb") as output:
                shutil.copyfileobj(video.file, output)

        if telemetry is not None and telemetry.filename:
            safe_telemetry_name = Path(telemetry.filename).name
            telemetry_path = upload_dir / f"{uuid4().hex}_{safe_telemetry_name}"
            with telemetry_path.open("wb") as output:
                shutil.copyfileobj(telemetry.file, output)

        if video_path is not None and telemetry_path is not None:
            reusable_session_id = _find_reusable_session(
                video_path,
                telemetry_path,
                run_cfg,
            )
            if reusable_session_id is not None:
                video_path.unlink()
                telemetry_path.unlink()
                return {
                    "session_id": reusable_session_id,
                    "status": "COMPLETED",
                    "status_url": f"/api/runs/{reusable_session_id}",
                    "reused": True,
                }

        session_id = create_session_id()
        _run_jobs[session_id] = _run_executor.submit(
            _run_analysis_job,
            run_cfg,
            session_id,
            video_path,
            telemetry_path,
        )

    return {
        "session_id": session_id,
        "status": "RUNNING",
        "status_url": f"/api/runs/{session_id}",
        "profile": "render-safe" if hosted_render else ("fast" if fast else "standard"),
    }


@app.get("/api/runs/{session_id}")
def get_run_status(session_id: str) -> dict[str, Any]:
    with _run_jobs_lock:
        future = _run_jobs.get(session_id)

    if future is not None and future.done():
        try:
            future.result()
        except Exception as exc:
            error_message = f"{type(exc).__name__}: {exc}"
            store = _open_store()
            try:
                store.conn.execute(
                    """
                    UPDATE sessions
                    SET status = 'FAILED', summary_text = ?, metrics_json = ?
                    WHERE session_id = ? AND status = 'RUNNING'
                    """,
                    (
                        f"Run failed: {error_message}",
                        json.dumps({"error": error_message}),
                        session_id,
                    ),
                )
                store.conn.commit()
            finally:
                store.close()
            return {"session_id": session_id, "status": "FAILED", "error": error_message}

    store = _open_store()
    try:
        session = store.conn.execute(
            "SELECT status, summary_text, metrics_json FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if not session:
            if future is None:
                raise HTTPException(status_code=404, detail="Analysis session not found")
            return {
                "session_id": session_id,
                "status": "RUNNING",
                "frames_processed": 0,
                "detections": 0,
                "security_alerts": 0,
            }

        counts = {
            "frames_processed": int(store.conn.execute(
                "SELECT COUNT(*) FROM frames WHERE session_id = ?", (session_id,)
            ).fetchone()[0]),
            "detections": int(store.conn.execute(
                "SELECT COUNT(*) FROM detections WHERE session_id = ?", (session_id,)
            ).fetchone()[0]),
            "security_alerts": int(store.conn.execute(
                "SELECT COUNT(*) FROM events WHERE session_id = ? AND UPPER(severity) != 'INFO'",
                (session_id,),
            ).fetchone()[0]),
        }
        try:
            metrics = json.loads(session["metrics_json"] or "{}")
        except json.JSONDecodeError:
            metrics = {}
        return {
            "session_id": session_id,
            "status": session["status"],
            "summary": session["summary_text"],
            "error": metrics.get("error"),
            **counts,
            "metrics": metrics if session["status"] == "COMPLETED" else {},
        }
    finally:
        store.close()


@app.get("/api/sessions/{session_id}/detections/{frame_index}/{track_id}/crop")
def detection_crop(session_id: str, frame_index: int, track_id: int) -> Response:
    store = _open_store()
    try:
        session_row = store.conn.execute(
            "SELECT metrics_json FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if not session_row:
            raise HTTPException(status_code=404, detail="Session not found")
        detection = store.conn.execute(
            """
            SELECT x1, y1, x2, y2 FROM detections
            WHERE session_id = ? AND frame_index = ? AND track_id = ?
            ORDER BY confidence DESC LIMIT 1
            """,
            (session_id, frame_index, track_id),
        ).fetchone()
        if not detection:
            raise HTTPException(status_code=404, detail="Detection evidence not found")
        try:
            session_frames_dir = (cfg.storage.frames_dir / session_id).resolve()
            session_frames_dir.relative_to(cfg.storage.frames_dir.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid session ID") from exc
        image_path = session_frames_dir / f"frame_{frame_index:08d}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            raise HTTPException(status_code=404, detail="Saved frame image not found")

        metrics = json.loads(session_row["metrics_json"] or "{}")
        original_width = int((metrics.get("video_metadata") or {}).get("width") or image.shape[1])
        scale = image.shape[1] / max(1, original_width)
        x1, y1, x2, y2 = (float(detection[key]) * scale for key in ("x1", "y1", "x2", "y2"))
        box_width = max(1.0, x2 - x1)
        box_height = max(1.0, y2 - y1)
        pad_x, pad_y = box_width * 0.3, box_height * 0.3
        left = max(0, int(x1 - pad_x))
        top = max(0, int(y1 - pad_y))
        right = min(image.shape[1], int(x2 + pad_x))
        bottom = min(image.shape[0], int(y2 + pad_y))
        crop = image[top:bottom, left:right]
        if crop.size == 0:
            raise HTTPException(status_code=422, detail="Detection bounds produced an empty image")
        ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise HTTPException(status_code=500, detail="Unable to encode detection crop")
        return Response(
            content=encoded.tobytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=3600"},
        )
    finally:
        store.close()


def _build_chat_response_sections(
    answer_text: str,
    evidence: list[dict[str, Any]],
    cited_event_ids: list[Any],
    events_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    cited_events = [
        events_by_id[event_id]
        for event_id in map(str, cited_event_ids)
        if event_id in events_by_id
    ]
    severity_order = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}
    highest_severity = max(
        (str(event.get("severity", "")).upper() for event in cited_events),
        key=lambda severity: severity_order.get(severity, 0),
        default="NONE",
    )
    severity_label = (
        "No rule-triggered alert is linked to this answer."
        if highest_severity == "NONE"
        else f"{len(cited_events)} cited rule alert(s); highest severity is {highest_severity}."
    )
    return {
        "answer": answer_text,
        "evidence": evidence,
        "severity": {
            "level": highest_severity,
            "label": severity_label,
            "event_ids": [str(event["event_id"]) for event in cited_events],
        },
    }


@app.post("/api/ask")
def api_ask(payload: dict[str, Any]) -> dict[str, Any]:
    question = str(payload.get("question") or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is required")

    store = _open_store()
    try:
        sid = payload.get("session_id") or store.get_latest_session_id()
        if not sid:
            raise HTTPException(status_code=404, detail="No session available")
        analyst = SecurityAnalyst(
            storage=store,
            use_ollama=cfg.analyst.use_ollama,
            ollama_url=cfg.analyst.ollama_url,
            ollama_model=cfg.analyst.ollama_model,
            timeout_sec=cfg.analyst.timeout_sec,
        )
        answer = analyst.answer_question(sid, question)
        session_row = store.conn.execute(
            "SELECT metrics_json FROM sessions WHERE session_id = ?", (sid,)
        ).fetchone()
        metrics = json.loads(session_row["metrics_json"] or "{}") if session_row else {}
        event_clips = metrics.get("event_clips") or {}
        event_rows = store.conn.execute(
            "SELECT * FROM events WHERE session_id = ? ORDER BY timestamp_sec", (sid,)
        ).fetchall()
        events_by_id = {str(row["event_id"]): dict(row) for row in event_rows}
        evidence = []
        for event_id in answer.get("cited_event_ids", []):
            event = events_by_id.get(str(event_id))
            if not event:
                continue
            clip_path = event_clips.get(str(event_id))
            evidence.append({
                "source": "security_event",
                "label": (
                    f"{event['event_type']} [{event['severity']}] at "
                    f"{event['timestamp_sec']}s — {event['reason']}"
                ),
                "snapshot_url": _to_web_path(event.get("evidence_path")),
                "clip_url": _to_web_path(clip_path),
                "timestamp_sec": event["timestamp_sec"],
                "frame_index": event["frame_index"],
                "severity": event["severity"],
            })
        frame_dir = cfg.storage.frames_dir / str(sid)
        for detection in answer.get("cited_detections", [])[:50]:
            frame_path = frame_dir / f"frame_{int(detection['frame_index']):08d}.jpg"
            evidence.append({
                "source": "detection",
                "label": (
                    f"{detection['class_name']} Track {detection['track_id']} "
                    f"at {detection['timestamp_sec']:.1f}s ({detection['confidence']:.0%})"
                ),
                "frame_url": _to_web_path(str(frame_path)) if frame_path.is_file() else None,
                "image_url": (
                    f"/api/sessions/{sid}/detections/"
                    f"{int(detection['frame_index'])}/{int(detection['track_id'])}/crop"
                ) if frame_path.is_file() else None,
                "timestamp_sec": detection["timestamp_sec"],
                "frame_index": detection["frame_index"],
                "class_name": detection["class_name"],
                "track_id": detection["track_id"],
                "confidence": detection["confidence"],
                "bbox_xyxy": [
                    detection["x1"],
                    detection["y1"],
                    detection["x2"],
                    detection["y2"],
                ],
            })
        for caption in answer.get("cited_captions", []):
            frame_path = frame_dir / f"frame_{int(caption['frame_index']):08d}.jpg"
            evidence.append({
                "source": "blip_caption",
                "label": f"BLIP scene caption at {caption['timestamp_sec']:.1f}s",
                "frame_url": _to_web_path(str(frame_path)) if frame_path.is_file() else None,
                "timestamp_sec": caption["timestamp_sec"],
                "frame_index": caption["frame_index"],
                "caption": caption["caption"],
            })
        answer["evidence"] = evidence
        answer["response_sections"] = _build_chat_response_sections(
            answer["answer"],
            evidence,
            answer.get("cited_event_ids", []),
            events_by_id,
        )
        return answer
    finally:
        store.close()


def _resolve_server_address(host: str, port: int) -> tuple[str, int, bool]:
    render_port = os.environ.get("PORT")
    port_override = os.environ.get("DRONEGUARD_PORT") or render_port
    try:
        configured_port = int(port_override or port)
    except ValueError as exc:
        raise ValueError("PORT and DRONEGUARD_PORT must be integers") from exc
    if not 1 <= configured_port <= 65535:
        raise ValueError("PORT and DRONEGUARD_PORT must be between 1 and 65535")

    configured_host = os.environ.get("DRONEGUARD_HOST")
    if configured_host is None:
        configured_host = "0.0.0.0" if render_port else host
    return configured_host, configured_port, render_port is None and not os.environ.get("DRONEGUARD_PORT")


def _port_is_in_use(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def _healthy_droneguard_server(port: int) -> bool:
    try:
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            health = json.loads(response.read().decode("utf-8"))
    except (OSError, URLError, ValueError):
        return False
    return isinstance(health, dict) and health.get("status") == "ok"


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    configured_host, configured_port, local_defaults = _resolve_server_address(host, port)
    if _port_is_in_use(configured_port):
        if local_defaults and _healthy_droneguard_server(configured_port):
            print(f"DroneGuard is already running at http://127.0.0.1:{configured_port}")
            return
        raise RuntimeError(
            f"Port {configured_port} is already in use. Stop its owner or set "
            "DRONEGUARD_PORT to another available local port."
        )
    uvicorn.run(app, host=configured_host, port=configured_port)


if __name__ == "__main__":
    serve()
