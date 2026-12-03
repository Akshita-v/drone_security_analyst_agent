import base64
import html
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vision_tracker import Detection


def draw_annotated_frame(
    frame_bgr: np.ndarray,
    timestamp_sec: float,
    matched_pairs: list[tuple[Detection, int]],
    restricted_zone: list[tuple[int, int]],
    main_gate_zone: list[tuple[int, int]],
    telemetry_match: dict[str, Any],
    active_alerts: list[str],
) -> np.ndarray:
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    scale = max(0.7, min(2.2, w / 1920.0))
    thick = max(2, int(round(3 * scale)))

    if len(main_gate_zone) >= 3:
        pts_gate = np.array(main_gate_zone, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts_gate], isClosed=True, color=(255, 200, 0), thickness=thick)

    if len(restricted_zone) >= 3:
        pts_res = np.array(restricted_zone, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts_res], isClosed=True, color=(0, 0, 255), thickness=thick + 1)

    for det, tid in matched_pairs:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        color = (0, 255, 120) if det.class_name == "person" else (0, 190, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick)
        label = f"{det.class_name.upper()} | ID {tid} | {det.confidence:.0%}"
        font_scale = 0.8 * scale
        text_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        padding = max(4, int(5 * scale))
        label_x = max(0, min(x1, w - text_size[0] - 2 * padding))
        label_y = y1 - text_size[1] - baseline - 2 * padding
        if label_y < 0:
            label_y = min(h - text_size[1] - baseline - 2 * padding, y1 + thick)
        cv2.rectangle(
            canvas,
            (label_x, label_y),
            (label_x + text_size[0] + 2 * padding, label_y + text_size[1] + baseline + 2 * padding),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (label_x + padding, label_y + text_size[1] + padding),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thick,
            cv2.LINE_AA,
        )

    t_rec = telemetry_match.get("record") or {}
    hud_text = (
        f"T={timestamp_sec:.1f}s | Telem={telemetry_match.get('status', 'N/A')} | "
        f"Bat={t_rec.get('battery', 'N/A')}% | Alt={t_rec.get('altitude_m', 'N/A')}m | "
        f"Link={t_rec.get('link_quality', 'N/A')}%"
    )
    hud_h = int(56 * scale)
    cv2.rectangle(canvas, (16, 16), (min(w - 16, int(1350 * scale)), 16 + hud_h), (15, 23, 42), -1)
    cv2.putText(
        canvas,
        hud_text,
        (28, 16 + int(37 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75 * scale,
        (248, 250, 252),
        max(2, int(round(2 * scale))),
        cv2.LINE_AA,
    )

    if active_alerts:
        alert_banner = "ALERT: " + " | ".join(active_alerts)
        top_y = 26 + hud_h
        ban_h = int(56 * scale)
        cv2.rectangle(canvas, (16, top_y), (min(w - 16, int(1550 * scale)), top_y + ban_h), (0, 0, 210), -1)
        cv2.putText(
            canvas,
            alert_banner[:110],
            (28, top_y + int(37 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75 * scale,
            (255, 255, 255),
            max(2, int(round(2 * scale))),
            cv2.LINE_AA,
        )

    return canvas


def _img_to_data_uri(img_path: str | None) -> str:
    if not img_path:
        return ""
    p = Path(img_path)
    if not p.is_file():
        return ""
    try:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except OSError:
        return ""


def generate_session_reports(
    reports_dir: Path,
    session_id: str,
    summary: str,
    metrics: dict[str, Any],
    events: list[dict[str, Any]],
    class_counts: list[dict[str, Any]],
    captions: list[dict[str, Any]],
    annotated_video_path: str | None = None,
) -> dict[str, str]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    html_path = reports_dir / f"{session_id}_report.html"
    md_path = reports_dir / f"{session_id}_report.md"
    json_path = reports_dir / f"{session_id}_report.json"

    # 1. JSON Report
    payload = {
        "session_id": session_id,
        "summary": summary,
        "annotated_video": annotated_video_path,
        "alert_summary": metrics.get("alert_summary", ""),
        "metrics": metrics,
        "class_counts": class_counts,
        "events": events,
        "captions": captions,
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    # 2. Markdown Report
    security_events = [ev for ev in events if str(ev.get("severity", "")).upper() != "INFO"]
    detection_notifications = [ev for ev in events if str(ev.get("severity", "")).upper() == "INFO"]
    md_lines = [
        f"# DroneGuard Security Analyst Report — `{session_id}`",
        "",
        "## Executive Summary",
        summary,
        "",
        "## Alert Summary",
        metrics.get("alert_summary", "No alert summary available."),
        "",
        "## Artifacts",
        f"- **Annotated Video:** `{annotated_video_path or 'N/A'}`",
        f"- **HTML Report:** `{html_path}`",
        f"- **JSON Report:** `{json_path}`",
        "",
        "## Processing & Telemetry Metrics",
        f"- **Sampled Frames:** {metrics.get('sampled_frames', 0)}",
        f"- **Motion Frames Processed:** {metrics.get('motion_frames_processed', 0)}",
        f"- **Static Frames Skipped:** {metrics.get('skipped_static_frames', 0)}",
        f"- **Valid Telemetry Records:** {metrics.get('telemetry_records_valid', 0)}",
        f"- **Telemetry Sync Statuses:** {json.dumps(metrics.get('telemetry_status_counts', {}), sort_keys=True)}",
        f"- **Confidence Thresholds:** {json.dumps(metrics.get('confidence_thresholds', {}), sort_keys=True)}",
        f"- **Rule Thresholds:** {json.dumps(metrics.get('rule_thresholds', {}), sort_keys=True)}",
        f"- **Battery/Link Changes:** {len(metrics.get('telemetry_changes', []))}",
        f"- **Security Alerts:** {metrics.get('events_triggered', len(security_events))}",
        f"- **Person Detection Notifications:** {metrics.get('detection_notifications', len(detection_notifications))}",
        f"- **BLIP Caption Calls:** {metrics.get('blip_caption_calls', 0)}",
        f"- **BLIP Captioning Error:** {metrics.get('caption_error') or 'None'}",
        f"- **Total Elapsed Time:** {metrics.get('elapsed_sec', 0)}s",
        "",
        "## Detected Objects",
    ]
    if class_counts:
        for c in class_counts:
            md_lines.append(
                f"- **{c.get('class_name', 'unknown')}**: "
                f"{c.get('unique_tracks', 0)} unique track(s), {c.get('count', 0)} detection(s)"
            )
    else:
        md_lines.append("- No target objects detected.")
    md_lines.append(
        f"- **Person/bicycle overlap candidates:** {metrics.get('cyclist_candidate_pairs', 0)} "
        "(visual co-detections; not confirmed rider identities)"
    )

    md_lines.extend(["", "## Telemetry Changes"])
    telemetry_changes = metrics.get("telemetry_changes", [])
    if telemetry_changes:
        for change in telemetry_changes:
            md_lines.append(
                f"- **{change.get('timestamp_sec', 0)}s:** "
                + "; ".join(change.get("changes", []))
            )
    else:
        md_lines.append("- No battery or link-quality changes were observed between matched samples.")

    md_lines.extend(["", "## Person Detection Notifications"])
    if detection_notifications:
        for ev in detection_notifications:
            md_lines.extend([
                f"- **{ev.get('event_id', 'EVT')}** Track {ev.get('track_id', 'N/A')} at "
                f"{ev.get('timestamp_sec', 0)}s — {ev.get('reason', '')}",
                f"  Evidence: `{ev.get('evidence_path') or 'N/A'}`",
            ])
    else:
        md_lines.append("- No person detection notifications were recorded.")

    md_lines.extend(["", "## Security Alerts & Evidence"])
    if security_events:
        for ev in security_events:
            md_lines.extend([
                f"### [{ev.get('event_id', 'EVT')}] {ev.get('event_type', 'ALERT')} — Severity: {ev.get('severity', 'INFO')}",
                f"- **Rule ID:** {ev.get('rule_id', 'N/A')} | **Time:** {ev.get('timestamp_sec', 0)}s | **Zone:** {ev.get('zone_name', 'N/A')} | **Track ID:** {ev.get('track_id', 'N/A')}",
                f"- **Details:** {ev.get('reason', '')}",
                f"- **Telemetry Status:** {ev.get('telemetry_status', 'N/A')}",
                f"- **BLIP Scene Caption:** {ev.get('caption') or 'N/A'}",
                f"- **Evidence Snapshot:** `{ev.get('evidence_path') or 'N/A'}`",
                f"- **Evidence Clip:** `{ev.get('evidence_clip_path') or 'N/A'}`",
                "",
            ])
    else:
        md_lines.append("- No deterministic security rule violations triggered.")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 3. Standalone Visual HTML Report
    event_cards = ""
    if events:
        for ev in events:
            img_uri = _img_to_data_uri(ev.get("evidence_path"))
            img_tag = (
                f'<img src="{img_uri}" alt="Evidence {html.escape(str(ev.get("event_id", "")))}" />'
                if img_uri
                else '<p class="muted">No snapshot image available for this alert.</p>'
            )
            clip_path = ev.get("evidence_clip_path")
            clip_uri = (
                Path(os.path.relpath(str(clip_path), str(reports_dir))).as_posix()
                if clip_path else None
            )
            clip_tag = (
                f'<video controls preload="metadata" src="{html.escape(clip_uri)}"></video>'
                if clip_uri else ""
            )
            sev = str(ev.get("severity", "MEDIUM")).upper()
            sev_color = (
                "#ef4444" if sev in ("HIGH", "CRITICAL")
                else "#0ea5e9" if sev == "INFO"
                else "#f59e0b"
            )
            event_cards += f"""
            <div class="event-card">
              <div class="event-head">
                <span class="badge" style="background:{sev_color};">{html.escape(sev)}</span>
                <strong>{html.escape(str(ev.get('event_id', '')))} — {html.escape(str(ev.get('event_type', '')))}</strong>
                <span class="muted">@ {html.escape(str(ev.get('timestamp_sec', 0)))}s | Track: {html.escape(str(ev.get('track_id', 'N/A')))} | Zone: {html.escape(str(ev.get('zone_name', 'N/A')))}</span>
              </div>
              <p>{html.escape(str(ev.get('reason', '')))}</p>
              <p class="muted">Telemetry: {html.escape(str(ev.get('telemetry_status', 'N/A')))} | Scene: {html.escape(str(ev.get('caption') or 'N/A'))}</p>
              {clip_tag}
              {img_tag}
            </div>
            """
    else:
        event_cards = "<p class='muted'>No detection notifications or security-rule alerts were recorded.</p>"

    obj_rows = "".join(
        f"<tr><td>{html.escape(str(c.get('class_name', '')))}</td><td>{html.escape(str(c.get('unique_tracks', 0)))}</td><td>{html.escape(str(c.get('count', 0)))}</td></tr>"
        for c in class_counts
    ) or "<tr><td colspan='3'>No detections recorded</td></tr>"

    cap_rows = "".join(
        f"<tr><td>{html.escape(str(c.get('timestamp_sec', 0)))}s</td><td>{html.escape(str(c.get('caption', '')))}</td><td>{html.escape(str(c.get('telemetry_status', 'N/A')))}</td></tr>"
        for c in captions
    ) or "<tr><td colspan='3'>No captions generated</td></tr>"
    telemetry_change_html = "".join(
        f"<p>{html.escape(str(change.get('timestamp_sec', 0)))}s: "
        f"{html.escape('; '.join(change.get('changes', [])))}</p>"
        for change in telemetry_changes
    ) or "<p class='muted'>No battery or link-quality changes were observed between matched samples.</p>"
    caption_status_html = (
        f"<p class='warning'>BLIP captioning unavailable: {html.escape(str(metrics['caption_error']))}</p>"
        if metrics.get("caption_error")
        else ""
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>DroneGuard Security Report — {html.escape(session_id)}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 28px; }}
    .wrap {{ max-width: 1020px; margin: 0 auto; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 20px; margin-bottom: 20px; }}
    h1, h2 {{ margin-top: 0; color: #f8fafc; }}
    .summary {{ font-size: 1.1rem; color: #38bdf8; font-weight: 600; }}
    .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
    .stat {{ background: #0f172a; padding: 14px; border-radius: 10px; border: 1px solid #334155; }}
    .stat .num {{ font-size: 1.5rem; font-weight: 700; color: #f8fafc; }}
    .stat .lbl {{ font-size: 0.8rem; color: #94a3b8; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
    th, td {{ text-align: left; padding: 10px; border-bottom: 1px solid #334155; }}
    th {{ color: #94a3b8; font-size: 0.85rem; }}
    .event-card {{ background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 14px; }}
    .event-head {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
    .badge {{ color: #fff; padding: 3px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }}
    .muted {{ color: #94a3b8; font-size: 0.88rem; }}
    .warning {{ color: #fbbf24; }}
    img {{ max-width: 100%; border-radius: 8px; margin-top: 10px; border: 1px solid #475569; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>DroneGuard Security Analysis Report</h1>
      <div class="muted">Session ID: {html.escape(session_id)} | Annotated Video: {html.escape(str(annotated_video_path or 'N/A'))}</div>
      <p class="summary">{html.escape(summary)}</p>
      <p class="summary">{html.escape(str(metrics.get('alert_summary', 'No alert summary available.')))}</p>
      {caption_status_html}
      <div class="grid">
        <div class="stat"><div class="num">{html.escape(str(metrics.get('sampled_frames', 0)))}</div><div class="lbl">Sampled Frames</div></div>
        <div class="stat"><div class="num">{html.escape(str(metrics.get('motion_frames_processed', 0)))}</div><div class="lbl">Motion Frames</div></div>
        <div class="stat"><div class="num">{html.escape(str(metrics.get('skipped_static_frames', 0)))}</div><div class="lbl">Static Frames</div></div>
        <div class="stat"><div class="num">{html.escape(str(metrics.get('telemetry_records_valid', 0)))}</div><div class="lbl">Valid Telemetry Rows</div></div>
        <div class="stat"><div class="num">{html.escape(str(metrics.get('events_triggered', len(security_events))))}</div><div class="lbl">Security Alerts</div></div>
        <div class="stat"><div class="num">{html.escape(str(metrics.get('detection_notifications', len(detection_notifications))))}</div><div class="lbl">Person Notifications</div></div>
        <div class="stat"><div class="num">{html.escape(str(metrics.get('elapsed_sec', 0)))}s</div><div class="lbl">Processing Time</div></div>
      </div>
    </div>

    <div class="card">
      <h2>Telemetry Changes</h2>
      {telemetry_change_html}
      <p class="muted">Synchronization by frame: {html.escape(json.dumps(metrics.get('telemetry_status_counts', {}), sort_keys=True))}</p>
      <p class="muted">Detection confidence thresholds: {html.escape(json.dumps(metrics.get('confidence_thresholds', {}), sort_keys=True))}</p>
    </div>

    <div class="card">
      <h2>Person Detection Notifications &amp; Security Alerts</h2>
      {event_cards}
    </div>

    <div class="card">
      <h2>Tracked Object Summary</h2>
      <table>
        <thead><tr><th>Class</th><th>Unique Tracks</th><th>Total Detections</th></tr></thead>
        <tbody>{obj_rows}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>VLM Scene Captions (BLIP)</h2>
      <table>
        <thead><tr><th>Time</th><th>Caption</th><th>Telemetry Sync</th></tr></thead>
        <tbody>{cap_rows}</tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")

    return {
        "html_report": str(html_path),
        "md_report": str(md_path),
        "json_report": str(json_path),
    }