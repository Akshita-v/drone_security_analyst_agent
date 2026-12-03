# DroneGuard — Drone Security Analyst

DroneGuard is a local-first prototype for reviewing drone video together with
flight telemetry. It samples a video, detects and tracks configured objects,
aligns telemetry to sampled moments, evaluates deterministic security rules, and
saves a searchable evidence timeline to SQLite. Operators can review the results
in a browser dashboard or from the command line.

> **Prototype, not an autonomous security decision-maker.** Object detections,
> tracks, generated scene captions, and rule alerts can be wrong or incomplete.
> Verify an alert against its saved frame/video evidence and the configured rule
> zones before acting on it.

## Contents

- [Project purpose and value](#project-purpose-and-value)
- [Goals and scope](#goals-and-scope)
- [Features](#features)
- [Architecture and data flow](#architecture-and-data-flow)
- [Technology and component map](#technology-and-component-map)
- [Requirements and installation](#requirements-and-installation)
- [Run the prototype](#run-the-prototype)
- [Use the browser dashboard](#use-the-browser-dashboard)
- [Activity and searchable index](#activity-and-searchable-index)
- [Security rules and evidence](#security-rules-and-evidence)
- [Reports and output files](#reports-and-output-files)
- [SQLite data model](#sqlite-data-model)
- [Configuration](#configuration)
- [Automated tests](#automated-tests)
- [Local Windows deployment](#local-windows-deployment)
- [Limitations and responsible interpretation](#limitations-and-responsible-interpretation)
- [Troubleshooting](#troubleshooting)
- [Project layout](#project-layout)
- [Further project specification](#further-project-specification)

## Project purpose and value

Security teams and flight operators may need to review long aerial recordings
alongside timestamped flight telemetry. Finding a person, vehicle, or event by
manually scrubbing a video is time-consuming, and video alone does not explain
what the aircraft reported at that moment.

DroneGuard creates a local, time-based index of sampled video frames and their
detected objects. It adds telemetry context, configurable rule alerts, evidence
snapshots/clips, generated scene descriptions, and reports. The intended value is
to help a human analyst:

1. Review an operation as a chronological activity log.
2. Locate a frame by object class or video-time range.
3. Check nearby telemetry and synchronization status.
4. See which configured rule generated an alert and inspect supporting evidence.
5. Ask questions answered from the selected session's saved records.

The app is designed as a **prototype and analyst aid**. It does not identify a
person, verify a vehicle make/model, infer a site location, or replace human
review.

## Goals and scope

### In scope

- Local video and CSV/JSON telemetry ingestion.
- Session-isolated input copies and repeatable run artifacts.
- Configurable video sampling and motion gating.
- YOLO object detection and cross-frame IoU tracking.
- Time-aligned telemetry with explicit missing/out-of-tolerance states.
- Deterministic, configurable rules and pixel-coordinate polygon zones.
- SQLite persistence and object/time/caption searches.
- Evidence frames, alert clips, annotated video, and HTML/Markdown/JSON reports.
- Browser UI, command-line runs/search/Q&A, and local Windows launch script.

### Not a goal of this prototype

- Public internet hosting, user accounts, access roles, or multi-user authorization.
- Forensic-grade identity verification or guaranteed object counts.
- Automatic site mapping or named zone discovery.
- A trained, site-specific model or comprehensive alert tuning for every camera.
- Cloud storage, a managed database, or a distributed job queue.

## Features

### Video analysis

- OpenCV reads the source video and samples it at the configured target FPS.
- A blurred grayscale frame-difference score is recorded for each sampled frame.
- Motion-gated frames go to YOLOv8 for object detection; static sampled frames
  remain in the activity/frame timeline even when detection is skipped.
- Detections are associated into tracks using bounding-box IoU and a configurable
  maximum gap.
- Annotated frames/video include labels, confidence, track IDs, and configured
  zone overlays.

### Telemetry

- CSV or JSON records are parsed using timezone-aware ISO timestamps.
- Invalid timestamps are skipped; duplicate timestamp instants keep the last
  parsed record; valid records are ordered chronologically.
- Numeric telemetry values are range-checked. Missing values remain missing.
- The nearest telemetry record is matched to a sampled video timestamp within a
  default tolerance of ±2 seconds.
- Frame and event records retain synchronization status and available telemetry
  fields. The dashboard displays unavailable values as `N/A`.
- Battery and link-quality changes are noted when consecutive matched samples
  contain different values.

### Detection and tracking

Default target classes include `person`, `bicycle`, `kite`, `car`, `motorcycle`,
`bus`, and `truck`. Confidence floors are class-specific:

| Class | Default confidence floor |
|---|---:|
| Person | 0.12 |
| Bicycle | 0.15 |
| Kite | 0.35 |
| Car, motorcycle, bus, truck | 0.40 |

These are starting values, not universal accuracy guarantees. High-resolution
inputs use overlapping image tiles to help retain small subjects. A lower
confidence person candidate is only retained in the special bicycle-overlap
case; person/bicycle overlap is not identity-verified rider classification.

### Browser console

Run the app locally and open `http://127.0.0.1:8000`. The console includes:

1. Video/telemetry upload and sampling-rate selection.
2. Saved-session selector and session status.
3. Session metrics, object counts, and annotated-video playback.
4. Sampled-frame gallery.
5. A suspicious security-alert feed, with informational person notifications
   separated from rule alerts.
6. An evidence library for snapshots and playable alert clips.
7. Chronological activity log with a text filter.
8. Indexed detection search by class/time and a separate BLIP caption search.
9. Frame-by-frame telemetry table with a text filter.
10. HTML, Markdown, and JSON report links.
11. Q&A chat with frame/event evidence links when available.

BLIP captions are generated descriptive text. They may be inaccurate and do not
count as object detections.

## Architecture and data flow

```mermaid
flowchart TD
    VIDEO[Video file] --> INGEST[Validate and copy to session]
    CSV[Telemetry CSV or JSON] --> INGEST
    INGEST --> SAMPLE[Decode, sample and score motion]
    INGEST --> TELEMETRY[Validate, normalize and align telemetry]
    SAMPLE --> DETECT[YOLO detections]
    DETECT --> TRACK[IoU association and track IDs]
    SAMPLE --> RULES[Deterministic rule engine]
    TRACK --> RULES
    TELEMETRY --> RULES
    SAMPLE --> CAPTION[BLIP keyframe/event captions]
    RULES --> EVIDENCE[Alert snapshot and source-video clip]
    TRACK --> ANNOTATE[Annotated frames and video]
    RULES --> ANNOTATE
    SAMPLE --> DB[(SQLite session/frame/detection/event records)]
    TELEMETRY --> DB
    TRACK --> DB
    RULES --> DB
    CAPTION --> DB
    DB --> INDEX[CLI and web object/time/caption index]
    DB --> QA[Evidence-grounded analyst Q&A]
    DB --> REPORT[HTML, Markdown and JSON reports]
    ANNOTATE --> REVIEW[Browser review]
    EVIDENCE --> REVIEW
    INDEX --> REVIEW
    QA --> REVIEW
    REPORT --> REVIEW
```

### Processing stages

1. **Ingest:** input files are validated and copied into the session directory;
   the original files are left untouched.
2. **Inspect and sample:** video metadata is read; frames are sampled at the
   requested rate and motion scores are calculated.
3. **Align telemetry:** each sampled timestamp gets a `MATCHED`,
   `OUTSIDE_TOLERANCE`, or `NO_TELEMETRY` result.
4. **Detect and track:** motion frames are passed through YOLO; detections are
   associated with track IDs.
5. **Evaluate rules:** detections, tracks, active-person duration, and configured
   polygons are checked against deterministic rules.
6. **Create evidence and annotations:** sampled frames/video are annotated;
   triggered events save snapshots and source-video clips.
7. **Persist and report:** frame, detection, event, and session records are
   stored in SQLite; reports and file artifacts are written under `outputs/`.
8. **Review and query:** the web UI, CLI, and analyst retrieve the saved session
   records for search and explanations.

## Technology and component map

| Component | Technology | Responsibility |
|---|---|---|
| Video sampling | Python, OpenCV, NumPy | Video metadata, frame decoding, stride sampling, motion score |
| Detection | Ultralytics YOLOv8n | Configured class inference and bounding boxes |
| Track association | Python/NumPy | Greedy IoU assignment, track IDs, duration/displacement |
| Telemetry | Python standard library | CSV/JSON loading, timestamp parsing, validation, synchronization |
| Scene descriptions | Hugging Face Transformers, BLIP | Sparse generated captions for selected frames |
| Persistence | SQLite | Sessions, sampled frames, detections, events, metrics |
| Web application | FastAPI, Uvicorn, HTML/CSS/JavaScript | Uploads, dashboard, API, local browser experience |
| Analyst | Python, optional local Ollama | Record-grounded summaries and question answering |
| Reports | Python standard library | HTML, Markdown, JSON output |
| Tests | Python `unittest` | Search, schema ordering, frame timeline, and rule evidence checks |

### Python module responsibilities

| File | Responsibility |
|---|---|
| `config.py` | Dataclass defaults for video, telemetry, detector, rules, captioning, storage, and analyst |
| `ingestion.py` | Validate input extensions and copy inputs into a session folder |
| `video_pipeline.py` | Inspect video and yield sampled frames with motion information |
| `telemetry_pipeline.py` | Read, validate, order, deduplicate, and time-align telemetry |
| `vision_tracker.py` | YOLO inference, confidence filtering, track association and summaries |
| `rules_engine.py` | Zone checks, behavior rules and event snapshot generation |
| `captioner.py` | Load and run the pretrained BLIP scene-caption model |
| `storage.py` | Create/use SQLite schema, batch writes, and query indexed evidence |
| `analyst.py` | Retrieve session evidence and produce deterministic/optional Ollama answers |
| `reporter.py` | Draw annotated frames and generate the three report formats |
| `main.py` | Pipeline orchestration and CLI entry point |
| `server.py` | FastAPI routes and local browser UI |
| `tests/` | Automated behavior tests |

## Requirements and installation

### Prerequisites

- Windows PowerShell (the commands below use PowerShell syntax).
- Python 3.10 or newer; Python 3.12 is used in the development environment.
- Sufficient disk space for input copies, sampled frames, annotated videos,
  snapshots, clips, and reports. High-resolution MP4 artifacts can be large.
- Internet access for the first-time YOLO/BLIP model download unless the weights
  are already available locally.

### Install Python packages

From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, either enable script execution
for the current user according to your organization's policy or invoke the
virtual environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The required Python packages are listed in `requirements.txt`: OpenCV, NumPy,
Ultralytics, PyTorch, Transformers, Pillow, FastAPI, Uvicorn, and
`python-multipart`.

## Run the prototype

### Analyze bundled sample inputs

```powershell
python .\main.py
```

The default video and telemetry inputs are configured in `config.py`. On Windows,
file paths are case-insensitive; the sample video may appear with an uppercase
`.MP4` extension in the `data` directory.

### Supply a different video or telemetry file

```powershell
python .\main.py `
  --video .\data\sample_video.MP4 `
  --telemetry .\data\sample_telemetry.csv `
  --fps 2
```

Supported video formats in the ingestion layer are MP4, AVI, and MOV. Telemetry
can be CSV or JSON. Sampling FPS can be set from 0.2 to 10 from the web upload
form; the pipeline configuration may be adjusted in `config.py` for other
controlled experiments.

### Ask a question from the CLI

```powershell
python .\main.py --ask "Were any bicycles detected?"
```

The CLI question command uses the latest saved session. The browser chat lets
you select a session explicitly.

### Command-line index searches

Searches default to the latest saved session. Use `--session-id` to select
another session:

```powershell
# Exact object class
python .\main.py --search-object person

# Class and inclusive elapsed-video time window (seconds)
python .\main.py --search-object bicycle --from-time 10 --to-time 25

# BLIP caption text search (separate from object detections)
python .\main.py --search-caption road --from-time 10 --to-time 25

# Target a prior session
python .\main.py --session-id DG-20261203-072557-2c52c7 --search-object truck
```

Each detection result includes video time, class, track ID, confidence, and
sampled source frame index. Caption search results are labeled as generated
descriptions, not detections.

At the end of an analysis run, the terminal shows periodic frame progress,
first-seen detections and track summaries, real rule-triggered alerts, index
counts, and the paths to generated artifacts. The same run exports
`detections.csv`, `alerts.csv`, `events.csv`, `indexed_frames.csv`, and
`activity_log.csv` under `outputs/csv/<session_id>/`. The frame index includes
empty sampled moments as well as detections, so a no-detection interval is
still represented.

The chat keeps visual evidence focused: alert questions show only matching
rule-alert snapshots/clips; object or person questions show one cropped,
annotated best-confidence image per detector track (up to three); report/summary
questions show up to three representative people crops, or other detections when
no people were indexed. These are selected examples, not continuous footage,
and detector tracks are not guaranteed to equal unique real-world people.

Replace `SESSION_ID` below with the ID printed after your run:

```powershell
python .\main.py --search-object person --session-id SESSION_ID
python .\main.py --ask "show me the alert evidence" --session-id SESSION_ID
```

### Start the browser UI manually

```powershell
python .\main.py --serve
```

The web upload form selects **Faster run** by default. This caps sampling at
1 FPS (or keeps a lower selected rate), disables BLIP captions, and caps YOLO
inference at 640 px for that run. Render-hosted runs always use these memory-safe
limits even if the checkbox is off, so analysis does not load YOLO and BLIP at
the same time. Local runs can use standard mode for denser, higher-resolution
analysis and BLIP descriptions. The CLI equivalent is:

```powershell
python .\main.py --fast
```

For further speed, lower the sampling rate (for example `--fps 0.5`). This
reduces temporal detail, so fast-moving events may fall between samples. First
runs can also be slower while model weights load; the terminal now prints
detector-load, detection, and BLIP timing metrics so later runs can identify
the dominant cost. Keep standard mode when you need denser temporal coverage or
BLIP descriptions.
In standard mode, informational person notifications do not force captions:
BLIP runs on scheduled keyframes and when an actual non-INFO security rule
alert triggers.

Then open `http://127.0.0.1:8000`. The UI supports file upload and analysis,
session selection, reports, annotated video, alert/evidence review, activity
and telemetry filtering, indexed searches, and Q&A.

## Use the browser dashboard

### Run a new session

1. Start the server with `python .\main.py --serve`.
2. Open `http://127.0.0.1:8000`.
3. Optionally select a video and telemetry file; leaving fields empty uses the
   configured sample paths.
4. Choose the sampling FPS and press **Analyze Video & Telemetry**.
5. The upload is accepted immediately and analysis runs in a single background
   worker. The page polls run status and displays saved frame, detection, and
   alert counts while processing, so health checks and other browser requests
   remain responsive during inference.
6. Wait for the run to complete. Heavy model initialization and video decoding
   can take time, particularly on the first run. A second analysis is rejected
   with a clear message until the active run finishes; failed or interrupted
   runs are shown as failed rather than appearing to complete successfully.
7. Select the new session from the saved-session list.

If the exact same video and telemetry are uploaded again, the server can load
an existing completed analysis instead of running object detection again. Reuse
requires matching input contents, compatible rule/confidence settings, enough
sampled frames for the requested rate, and existing report/video artifacts.
The dashboard identifies a reused session; different inputs still require
inference.

### Review a session

- **Overview:** summary, metrics, object counts, confidence thresholds, and
  annotated-video playback.
- **Sampled frames:** image cards with source frame number, elapsed time, motion,
  and telemetry sync state.
- **Security alerts:** non-INFO rule events only, with reason, telemetry context,
  scene caption if available, snapshot, and evidence clip. Expand the clearly
  marked demo cards to preview alert formatting; demo cards are not session data.
- **Person notifications:** informational detections are separated from
  suspicious-rule alerts to avoid treating every person as suspicious.
- **Evidence library:** one card per event with a saved snapshot and a playable
  or downloadable alert clip when one exists.
- **Activity log:** chronological sampled moments; the text filter narrows the
  visible log by words such as `person`, `bicycle`, `MATCHED`, or caption text.
- **Indexed search:** object class plus optional start/end seconds; optional
  caption text is searched separately.
- **Frame & telemetry log:** one detailed row per sampled frame with source
  frame index/link, millisecond-resolution video time, motion score, detections,
  track IDs/confidences, telemetry sync/time/delta, battery, altitude, speed,
  link quality, heading, available coordinates, mission/dock state, observed
  changes, and caption. Missing values display as `N/A`.
- **Reports:** links to HTML, Markdown, and JSON.
- **Ask DroneGuard:** asks questions about the selected session and shows a
  structured **Answer → Evidence → Severity** response. Evidence links cite
  stored frame/detection/event records; severity reports the highest linked
  rule-event severity or explicitly says no rule alert is linked.

## Activity and searchable index

DroneGuard preserves **one row per sampled video moment**, even when a frame is
static or contains no target detections. In SQLite, the `frames` table is the
timeline and `detections` stores the objects observed at sampled frames. The
dashboard session log uses buttons: click a session ID to load its footage
summary, alert records, evidence, activity, detailed telemetry, and reports.
Activity and telemetry text filters search the currently selected session.

### Search contract

| Filter | Behavior |
|---|---|
| Object class | Exact class-name match, case-insensitive (`person`, `bicycle`, `truck`, etc.) |
| Start time | Optional inclusive elapsed time in seconds |
| End time | Optional inclusive elapsed time in seconds |
| Class + time | Filters must all match |
| Caption text | Separate case-insensitive substring search over non-empty BLIP captions |
| Empty frame | Remains visible in activity/frame timeline, but has no detection result |
| Reversed time window | `start_sec > end_sec` is rejected with a validation message |

Example SQLite queries for analysis (run from Python or a SQLite client):

```sql
-- Sampled frame timeline, including frames with zero detections
SELECT frame_index, timestamp_sec, motion_score, has_motion, telemetry_status, caption
FROM frames
WHERE session_id = ?
ORDER BY timestamp_sec, frame_index;

-- Detections of an exact class during a video-time window
SELECT frame_index, timestamp_sec, track_id, class_name, confidence, x1, y1, x2, y2
FROM detections
WHERE session_id = ?
  AND LOWER(class_name) = LOWER(?)
  AND timestamp_sec >= ?
  AND timestamp_sec <= ?
ORDER BY timestamp_sec, frame_index, track_id;

-- Search generated captions independently of detections
SELECT frame_index, timestamp_sec, caption
FROM frames
WHERE session_id = ?
  AND LOWER(caption) LIKE LOWER(?)
ORDER BY timestamp_sec, frame_index;
```

Use parameters in application queries; do not build SQL by interpolating user
input. The CLI and web UI use parameterized SQLite queries.

## Security rules and evidence

Rule processing is deterministic and configuration-driven. Zone names are
pixel-coordinate polygons relative to the source video. The default polygons
are empty, so site-specific rules that rely on a gate or restricted area cannot
run until the actual polygon coordinates are configured.

| Rule/event | Default behavior |
|---|---|
| `restricted_zone_entry` | High severity when a tracked object enters the configured restricted polygon |
| `repeated_entry` | High severity after a configured minimum number of entries following an exit |
| `loitering` | Medium severity for a person observed in the main-gate/restricted polygon for at least 5 seconds and 3 observations |
| `vehicle_stopped` | Medium severity for a tracked vehicle lasting at least 4 seconds with total tracked displacement no more than 20 pixels |
| `multiple_persons` | Medium severity when at least two active person tracks persist for 2 seconds |
| `person_detected` | INFO notification for a new person track; this is not a suspicious-activity alert |

Rule values are defined in the `RuleConfig` dataclass in `config.py`. Evidence
snapshots are written when events trigger. Non-informational security alerts
also receive an MP4 source-video clip with up to 3 seconds before and 5 seconds
after the event, clamped to video boundaries. Clips are not generated for an
informational-only person notification.

No alert is a valid result. If no configured rule is triggered, DroneGuard
reports that fact; it does not fabricate an alert to make the dashboard appear
active.

## Reports and output files

For each completed session `<session_id>`, DroneGuard writes:

| Output | Location | Contents |
|---|---|---|
| SQLite database | `outputs/droneguard.db` | Session, frame, detection, event, caption, and metrics records |
| Session input copies | `outputs/sessions/<session_id>/` | Copied source video and telemetry |
| Annotated video | `outputs/annotated/<session_id>_annotated.mp4` | Sampled output video with boxes, IDs, HUD, zones, and alerts |
| Sampled frames | `outputs/frames/<session_id>/` | Annotated JPEG images indexed by source frame number |
| Evidence snapshots | `outputs/evidence/<session_id>/` | Event JPEG evidence images |
| Alert clips | `outputs/evidence/<session_id>/clips/` | Source-video MP4 snippets for rule alerts |
| HTML report | `outputs/reports/<session_id>_report.html` | Standalone visual report with metrics and evidence |
| Markdown report | `outputs/reports/<session_id>_report.md` | Portable text report |
| JSON report | `outputs/reports/<session_id>_report.json` | Structured session data and metrics |
| CSV exports | `outputs/csv/<session_id>/` | Detection, alert, event, indexed-frame, and activity-log exports |

The web dashboard puts the sampled-frame gallery after the reports section so
frames are available at the bottom of the review page. The terminal prints the
session ID, summary, detection and track logs, actual alert evidence paths,
annotated video, report paths, and actionable search/ask commands. The actual
number of alerts and detections depends on the input and configured rules.

## SQLite data model

The prototype keeps the existing SQLite schema and creates tables when needed:

| Table | Role | Representative fields |
|---|---|---|
| `sessions` | One row per processing run | `session_id`, input paths, status, summary, `metrics_json` |
| `frames` | One row per sampled frame | source frame index, elapsed timestamp, motion score/state, telemetry status/data, caption |
| `detections` | One row per detected object | frame, time, track ID, class, confidence, bounding box |
| `events` | One row per notification or rule event | rule ID, severity, time, track/zone, reason, telemetry, evidence path, caption |

Session ordering uses SQLite row order rather than assuming a `created_at`
column exists. Alert clip mappings and run metrics are stored in the session's
`metrics_json`, avoiding a schema-breaking events-table migration.

## Configuration

Defaults are grouped into dataclasses in `config.py`:

| Config | Important defaults |
|---|---|
| `VideoConfig` | 2 FPS sampling, up to 400 sampled frames, motion threshold 1.5 |
| `TelemetryConfig` | 2.0-second alignment tolerance |
| `VisionConfig` | `yolov8n.pt`, 1280 inference image size, target classes and confidence floors |
| `RuleConfig` | empty zones, rule duration/displacement thresholds, evidence clips enabled |
| `CaptionConfig` | BLIP base model, captions at keyframe intervals and on events |
| `StorageConfig` | SQLite DB, session, frame, evidence, annotated, and report folders under `outputs/` |
| `AnalystConfig` | optional Ollama endpoint at `http://localhost:11434/api/generate` |

To configure a real zone, edit the polygon in `RuleConfig` in `config.py` using
source-video pixel coordinates, for example:

```python
restricted_zone = [(120, 80), (480, 90), (470, 360), (130, 350)]
```

The coordinates above are only an illustrative shape; replace them with points
measured for the actual camera/video. Do not copy example coordinates as if they
represented a real site boundary. Check the annotated frames after configuration
to verify polygon placement.

## Automated tests

Run all behavior tests with Python's built-in `unittest` runner:

```powershell
python -m unittest discover -s tests -v
```

Current automated coverage:

| Test | Expected behavior |
|---|---|
| `test_activity_keeps_frames_without_detections` | Timeline includes empty sampled frames with zero detections |
| `test_detection_search_filters_by_class_and_time` | Class/time query returns only matching object records |
| `test_caption_search_filters_text_and_time` | Caption substring/time query finds caption rows independently |
| `test_search_rejects_reversed_time_range` | Invalid start/end order raises a validation error |
| `test_latest_session_uses_row_order_without_created_at` | Latest session works without a `created_at` column |
| `test_restricted_zone_entry_saves_evidence` | Configured zone entry emits a high-severity event and writes a snapshot |
| `test_detection_answer_without_rule_event_has_no_alert_severity` | Detection-only answers do not claim a rule alert |
| `test_cited_alert_reports_its_highest_severity` | A cited rule event reports its stored severity and event ID |

For an end-to-end sample run, execute `python .\main.py`, then verify the session
in the browser or query `outputs/droneguard.db`. YOLO/BLIP model inference is
environment- and model-dependent, so the automated tests use small synthetic
records and frames rather than asserting exact detections from the sample video.

## Local Windows deployment

DroneGuard can be launched as a local workstation application:

```powershell
python -m pip install -r requirements.txt
.\start_droneguard.ps1
```

The launcher starts the app, waits for `/health`, and opens
`http://127.0.0.1:8000`. If the port is already running a healthy DroneGuard
server, it opens that server instead. To use a different local port:

```powershell
$env:DRONEGUARD_PORT = "8010"
.\start_droneguard.ps1
```

The server binds to loopback (`127.0.0.1`) only. Persistent application data
remains under the project `outputs/` directory, including the SQLite database,
uploads, sessions, frames, evidence, and reports. The launcher writes:

- `outputs/server.stdout.log`
- `outputs/server.stderr.log`

Back up the `outputs/` folder to preserve runs. Model weights may be cached
separately by the installed libraries.

### Deploy on Render

For a Render Web Service, use `pip install -r requirements.txt` as the build
command and `python server.py` as the start command. The server reads Render's
`PORT` environment variable and binds to `0.0.0.0` when it is present. For
local use, `python server.py` keeps using `127.0.0.1:8000`; if a healthy
DroneGuard server is already listening there, it prints its URL and exits
without trying to start a duplicate. Set `DRONEGUARD_PORT=8010` to choose a
different local port.

Render's local filesystem may be temporary. Configure persistent storage for
`outputs/` if uploaded videos, SQLite history, reports, and evidence must
survive service restarts or redeployments.

If the upload page reports an empty or non-JSON response, check the Render
service's deploy/runtime logs for a restart, out-of-memory termination, or
request-size rejection. The dashboard now reports the HTTP status/body and
retries temporary failures while polling an accepted run. If the upload request
itself loses its response, refresh the session list before uploading again—the
server may have accepted the run even though the browser did not receive its
session ID.

### Network exposure warning

This prototype has no login, user roles, CSRF protections, or production upload
limits. Do not expose it directly to the internet, bind it to a public interface,
or port-forward it from a router. A public deployment would need a separate
security and operational design, including authentication, authorization, TLS,
upload limits, persistent object storage, database backup/recovery, and
monitoring.

## Limitations and responsible interpretation

- **Sample rate:** processing is performed on sampled frames, not every decoded
  source frame. A short event between samples can be missed.
- **Motion gating:** static frames are logged, but object inference is skipped on
  frames below the motion threshold.
- **Tracking:** IoU-based tracks can split, merge, or associate the wrong boxes;
  unique track count is not guaranteed to equal the number of real objects.
- **Small aerial subjects:** performance depends on image resolution, contrast,
  camera angle, lighting, model classes, and confidence thresholds.
- **Cyclists:** separate person/bicycle tracks and overlapping boxes are possible
  rider candidates, not an identity-confirmed cyclist count.
- **Vehicle descriptions:** YOLO's generic `truck` class does not verify make,
  model, color, or a named location.
- **BLIP captions:** generated captions may hallucinate objects or actions. A
  caption is never a detector record and should not alone be used as evidence.
- **Zones:** polygon coordinates are specific to source-video pixel geometry.
  Empty or incorrectly placed polygons prevent meaningful location-based alerts.
- **Alert tuning:** short defaults are intended to make prototype tests possible;
  production thresholds need scene-specific validation to manage false positives
  and missed events.
- **Telemetry time:** the synchronization result depends on valid timezone-aware
  timestamps and the configured tolerance. Missing fields are not inferred.
- **Hardware:** model inference can be slow on CPU and requires sufficient
  memory. The first run may download model weights.

## Troubleshooting

### Hugging Face unauthenticated warning

The warning that requests are unauthenticated is informational. Public model
downloads can still work, but anonymous requests may be slower or rate-limited.
If needed, create a Hugging Face read token and set it only in the current
PowerShell session:

```powershell
$env:HF_TOKEN = "hf_your_token_here"
python .\main.py
```

Do not commit the token, paste it into reports, or share it publicly. The token
is optional for public model downloads.

### Port 8000 is in use

Use another local port:

```powershell
$env:DRONEGUARD_PORT = "8010"
.\start_droneguard.ps1
```

### No security alerts appeared

Check the rule summary and configured polygons. Restricted-zone, repeated-entry,
and loitering behavior depends on valid pixel-coordinate polygons. Multiple-person
and stopped-vehicle rules require sufficient tracked observations/duration. Do
not add or report an alert unless the stored event and evidence support it.

### Unexpected object or caption

Review the saved sampled frame and confidence. Adjust class thresholds and
configuration only after checking representative frames. Treat a BLIP caption
as a generated description, not confirmation; the object index contains model
detections.

### Session artifacts are missing

Confirm the selected session status is `COMPLETED`, inspect its
`outputs/reports/` files and `outputs/server.stderr.log`, and verify that the
process has write access to the project `outputs/` directory.

## Project layout

```text
droneguard/
├── analyst.py                  # Session-grounded Q&A and summary generation
├── captioner.py                # BLIP scene captioning
├── config.py                   # Application configuration defaults
├── FEATURE_SPEC.md             # Product requirements, architecture and acceptance criteria
├── ingestion.py                # Input validation and session-isolated copies
├── main.py                     # Pipeline orchestration and CLI
├── README.md                   # Project and operation guide
├── reporter.py                 # Annotated video frames and HTML/MD/JSON reports
├── requirements.txt            # Python dependencies
├── rules_engine.py             # Security rule evaluation and event snapshots
├── server.py                   # Local FastAPI UI and JSON API
├── start_droneguard.ps1        # Windows local deployment launcher
├── storage.py                  # SQLite schema and query methods
├── telemetry_pipeline.py       # Telemetry validation and timestamp alignment
├── video_pipeline.py           # Video decoding, sampling and motion scores
├── vision_tracker.py           # YOLO detection and IoU-based tracking
├── data/
│   ├── sample_video.MP4         # Example video input
│   └── sample_telemetry.csv    # Example telemetry input
├── tests/
│   ├── test_frame_index.py     # SQLite frame and search tests
│   └── test_rules_engine.py    # Synthetic rule/evidence test
└── outputs/                    # Created at runtime; persistent local run data
```

The large example video and downloaded YOLO model weights are excluded from
Git. Provide your own video when running the CLI (for example,
`python .\main.py --video .\data\your_video.mp4 --telemetry .\data\sample_telemetry.csv`)
or upload it through the web dashboard. The telemetry CSV and application
source are included.

## Further project specification

See [`FEATURE_SPEC.md`](./FEATURE_SPEC.md) for the concise requirements
specification, user outcomes, architecture diagram, frame-index contract, and
acceptance criteria.
