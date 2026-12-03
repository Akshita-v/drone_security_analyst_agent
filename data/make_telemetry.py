import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

out_file = Path(__file__).resolve().parent / "sample_telemetry.csv"
out_file.parent.mkdir(parents=True, exist_ok=True)

start_time = datetime(2026, 12, 2, 17, 55, 0, tzinfo=timezone.utc)

with out_file.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "timestamp",
        "battery",
        "altitude_m",
        "speed_mps",
        "heading_deg",
        "link_quality",
        "mission_state",
        "dock_state",
    ])

    for sec in range(33):  # Covers a ~32-second clip (0s to 32s)
        ts = (start_time + timedelta(seconds=sec)).isoformat()
        battery = round(92.0 - sec * 0.25, 2)
        altitude_m = 28.5
        speed_mps = "" if sec == 10 else 1.8  # Intentional blank at 10s to test missing-value handling
        heading_deg = 135.0
        link_quality = 94.0 if sec < 24 else 68.0
        mission_state = "PATROL"
        dock_state = "AIRBORNE"

        writer.writerow([
            ts,
            battery,
            altitude_m,
            speed_mps,
            heading_deg,
            link_quality,
            mission_state,
            dock_state,
        ])

print("Created:", out_file.resolve())