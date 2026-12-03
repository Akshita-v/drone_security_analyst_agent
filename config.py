"""Configuration placeholder for DroneGuard."""
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"


@dataclass
class VideoConfig:
    video_path: Path = DATA_DIR / "sample_video.mp4"
    target_fps: float = 2.0
    fast_mode: bool = False
    max_frames: int = 400
    motion_threshold: float = 1.5
    blur_kernel: int = 5


@dataclass
class TelemetryConfig:
    telemetry_path: Path = DATA_DIR / "sample_telemetry.csv"
    sync_tolerance_sec: float = 2.0


@dataclass
class VisionConfig:
    yolo_model: str = "yolov8n.pt"
    imgsz: int = 1280
    conf_threshold: float = 0.10
    class_conf_thresholds: dict[str, float] = field(default_factory=lambda: {
        "person": 0.12,
        "bicycle": 0.15,
        "kite": 0.35,
        "motorcycle": 0.40,
        "car": 0.40,
        "bus": 0.40,
        "truck": 0.40,
    })
    iou_threshold: float = 0.45
    target_classes: tuple[str, ...] = ("person", "bicycle", "kite", "car", "motorcycle", "bus", "truck")
    track_iou_threshold: float = 0.20
    max_bridged_gap_sec: float = 15.0


@dataclass
class RuleConfig:
    restricted_zone: list[tuple[int, int]] = field(default_factory=list)
    main_gate_zone: list[tuple[int, int]] = field(default_factory=list)
    loiter_min_sec: float = 5.0
    loiter_min_obs: int = 3
    stopped_vehicle_min_sec: float = 4.0
    stopped_vehicle_max_disp_px: float = 20.0
    multi_person_min_sec: float = 2.0
    repeated_entry_min_count: int = 2
    save_evidence_frames: bool = True
    evidence_clip_pre_sec: float = 3.0
    evidence_clip_post_sec: float = 5.0


@dataclass
class CaptionConfig:
    enabled: bool = True
    model_name: str = "Salesforce/blip-image-captioning-base"
    keyframe_interval_sec: float = 15.0
    max_new_tokens: int = 35


@dataclass
class StorageConfig:
    db_path: Path = OUTPUT_DIR / "droneguard.db"
    sessions_dir: Path = OUTPUT_DIR / "sessions"
    evidence_dir: Path = OUTPUT_DIR / "evidence"
    annotated_dir: Path = OUTPUT_DIR / "annotated"
    reports_dir: Path = OUTPUT_DIR / "reports"
    frames_dir: Path = OUTPUT_DIR / "frames"
    batch_size: int = 25
    wal_mode: bool = True


@dataclass
class AnalystConfig:
    use_ollama: bool = True
    ollama_url: str = "http://localhost:11434/api/generate"
    ollama_model: str = "llama3.2"
    timeout_sec: int = 30


@dataclass
class AppConfig:
    video: VideoConfig = field(default_factory=VideoConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    rules: RuleConfig = field(default_factory=RuleConfig)
    caption: CaptionConfig = field(default_factory=CaptionConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    analyst: AnalystConfig = field(default_factory=AnalystConfig)


def get_config() -> AppConfig:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig()
    cfg.storage.sessions_dir.mkdir(parents=True, exist_ok=True)
    cfg.storage.evidence_dir.mkdir(parents=True, exist_ok=True)
    cfg.storage.annotated_dir.mkdir(parents=True, exist_ok=True)
    cfg.storage.reports_dir.mkdir(parents=True, exist_ok=True)
    cfg.storage.frames_dir.mkdir(parents=True, exist_ok=True)
    return cfg