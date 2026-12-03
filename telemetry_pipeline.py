"""Telemetry processing pipeline placeholder for DroneGuard."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def parse_iso_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        return None
    return dt.astimezone(timezone.utc)


def _to_float_in_range(val: Any, low: float | None = None, high: float | None = None) -> float | None:
    if val is None or val == "":
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if low is not None and num < low:
        return None
    if high is not None and num > high:
        return None
    return num


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def load_and_validate_telemetry(telemetry_path: str | Path) -> list[dict[str, Any]]:
    path = Path(telemetry_path)
    raw_rows: list[dict[str, Any]] = []

    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_rows.append(dict(row))
    elif path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            raw_rows = [r for r in data if isinstance(r, dict)]
        elif isinstance(data, dict) and isinstance(data.get("records"), list):
            raw_rows = [r for r in data["records"] if isinstance(r, dict)]
    else:
        raise ValueError(f"Unsupported telemetry file extension: {path.suffix}")

    validated: list[dict[str, Any]] = []
    for row in raw_rows:
        dt = parse_iso_timestamp(row.get("timestamp"))
        if dt is None:
            continue

        record = {
            "dt": dt,
            "timestamp": dt.isoformat(),
            "battery": _to_float_in_range(row.get("battery"), 0.0, 100.0),
            "altitude_m": _to_float_in_range(row.get("altitude_m"), -500.0, 10000.0),
            "speed_mps": _to_float_in_range(row.get("speed_mps"), 0.0, 200.0),
            "heading_deg": _to_float_in_range(row.get("heading_deg"), 0.0, 360.0),
            "link_quality": _to_float_in_range(row.get("link_quality"), 0.0, 100.0),
            "latitude": _to_float_in_range(row.get("latitude"), -90.0, 90.0),
            "longitude": _to_float_in_range(row.get("longitude"), -180.0, 180.0),
            "mission_state": _clean_str(row.get("mission_state")),
            "dock_state": _clean_str(row.get("dock_state")),
        }
        validated.append(record)

    validated.sort(key=lambda r: r["dt"])

    deduped_by_ts: dict[datetime, dict[str, Any]] = {}
    for rec in validated:
        deduped_by_ts[rec["dt"]] = rec

    ordered = sorted(deduped_by_ts.values(), key=lambda r: r["dt"])
    for idx, rec in enumerate(ordered):
        rec["rel_sec"] = round((rec["dt"] - ordered[0]["dt"]).total_seconds(), 3) if idx > 0 else 0.0
    return ordered


def match_telemetry_at_offset(
    records: list[dict[str, Any]],
    frame_rel_sec: float,
    tolerance_sec: float = 2.0,
) -> dict[str, Any]:
    if not records:
        return {
            "status": "NO_TELEMETRY",
            "delta_sec": None,
            "record": None,
        }

    best_rec = min(records, key=lambda r: abs(float(r["rel_sec"]) - float(frame_rel_sec)))
    delta = round(float(best_rec["rel_sec"]) - float(frame_rel_sec), 3)
    within = abs(delta) <= float(tolerance_sec)

    clean_rec = {k: v for k, v in best_rec.items() if k != "dt"}
    return {
        "status": "MATCHED" if within else "OUTSIDE_TOLERANCE",
        "delta_sec": delta,
        "record": clean_rec if within else None,
    }