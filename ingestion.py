"""Input ingestion placeholder for DroneGuard."""
from datetime import datetime
from pathlib import Path
import shutil
from uuid import uuid4

ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov"}
ALLOWED_TELEMETRY_EXTS = {".csv", ".json"}


def create_session_id() -> str:
    return f"DG-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:6]}"


def ingest_inputs(
    video_input: str | Path,
    telemetry_input: str | Path,
    sessions_root: str | Path,
    session_id: str | None = None,
) -> tuple[str, Path, Path]:
    video_src = Path(video_input).expanduser().resolve()
    telem_src = Path(telemetry_input).expanduser().resolve()

    if not video_src.is_file():
        raise FileNotFoundError(f"Video file not found: {video_src}")
    if not telem_src.is_file():
        raise FileNotFoundError(f"Telemetry file not found: {telem_src}")

    if video_src.suffix.lower() not in ALLOWED_VIDEO_EXTS:
        raise ValueError(f"Unsupported video format: {video_src.suffix}")
    if telem_src.suffix.lower() not in ALLOWED_TELEMETRY_EXTS:
        raise ValueError(f"Unsupported telemetry format: {telem_src.suffix}")

    if video_src.stat().st_size == 0:
        raise ValueError(f"Video file is empty: {video_src}")
    if telem_src.stat().st_size == 0:
        raise ValueError(f"Telemetry file is empty: {telem_src}")

    sid = session_id or create_session_id()
    session_dir = Path(sessions_root).resolve() / sid
    session_dir.mkdir(parents=True, exist_ok=True)

    video_dst = session_dir / f"video{video_src.suffix.lower()}"
    telem_dst = session_dir / f"telemetry{telem_src.suffix.lower()}"

    shutil.copy2(video_src, video_dst)
    shutil.copy2(telem_src, telem_dst)

    return sid, video_dst, telem_dst