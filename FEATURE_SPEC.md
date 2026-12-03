# DroneGuard Prototype Feature Specification

## Product value

DroneGuard turns drone video and flight telemetry into a local, time-aligned,
searchable evidence timeline. An operator can review what was detected, see why a
configured rule raised an alert, open the supporting frame or clip, and ask
evidence-grounded questions without relying on unsupported scene guesses.

The prototype is most useful when an operator needs to review a flight after the
fact, triage possible security events, or locate a frame by object class and video
time. It is an analyst aid, not an autonomous authority: detections and tracks can
be wrong or fragmented, BLIP captions can be inaccurate, and an alert is raised
only when its configured rule has sufficient evidence.

## Users and outcomes

| User | Need | DroneGuard outcome |
|---|---|---|
| Security analyst | Quickly understand activity and investigate suspicious events | Timestamped detection/activity log, alert summary, snapshots, clips, and Q&A |
| Flight operator | Relate video moments to vehicle state | Telemetry alignment and context on sampled frames and alerts |
| Reviewer | Reproduce and verify a conclusion | SQLite records and reports that link claims to frames and stored evidence |

## Functional requirements

1. **Input and session isolation:** accept a video and CSV/JSON telemetry, validate
   inputs, and store a run as a separate session.
2. **Sampling and motion:** sample video at a configurable FPS, compute motion
   metadata, and keep a database row for every sampled frame, including frames with
   no target detections.
3. **Telemetry alignment:** align the nearest valid telemetry record to each
   sampled video timestamp within a configured tolerance. Preserve missing fields
   as missing and report synchronization status rather than inventing values.
4. **Detection and tracking:** run configured object classes through YOLO, apply
   class confidence thresholds, associate detections into tracks, and render
   labeled boxes with confidence and track ID.
5. **Rule evaluation:** evaluate configured zone and behavior rules. A zone-based
   rule must not claim a location or trigger without its configured polygon.
6. **Evidence:** on a non-informational rule alert, persist the event metadata and
   an evidence snapshot; create a source-video clip around the event when enabled.
   Informational person notifications remain distinct from suspicious alerts.
7. **Frame index:** search detections by object class and inclusive video-time
   bounds. Search generated BLIP captions separately; a caption is descriptive text,
   not a confirmed object detection.
8. **Reports and interaction:** produce HTML, Markdown, and JSON reports; expose
   session selection, video, frames, alerts, searches, and evidence-grounded Q&A
   in the local web UI and terminal workflow.
9. **Persistence compatibility:** use the existing SQLite `sessions`, `frames`,
   `detections`, and `events` tables. Session ordering must not depend on a
   nonexistent `created_at` column.

## Quality and safety requirements

- **Traceability:** detection, alert, and answer references identify a session,
  video timestamp, frame, and available evidence path.
- **Honest uncertainty:** generic classes are not upgraded into make/model,
  identity, location, or rider-count claims without supporting records.
- **Graceful missing data:** absent telemetry fields and unavailable BLIP
  descriptions do not stop the rest of a run.
- **Local-first operation:** analysis, SQLite storage, and the browser UI run on
  the local machine. First-time model downloads may contact their model hosts.
- **Configurable rules:** thresholds and pixel-coordinate zones are explicit
  configuration, not hidden assumptions.

## Data pipeline architecture

```mermaid
flowchart LR
    V[Video file] --> I[Ingestion and session copy]
    I --> S[Frame sampling and motion scoring]
    S --> D[YOLO detections and track IDs]
    T[Telemetry CSV or JSON] --> TV[Validate and normalize]
    TV --> SY[Time alignment]
    S --> SY
    SY --> R[Rules and zone evaluation]
    D --> R
    S --> C[BLIP keyframe and alert captions]
    R --> E[Snapshots and event clips]
    D --> A[Annotated frames and video]
    R --> A
    SY --> DB[(SQLite session/frame/detection/event index)]
    D --> DB
    C --> DB
    R --> DB
    E --> DB
    DB --> Q[CLI and local web search / Q&A]
    DB --> RP[HTML, Markdown, and JSON reports]
    A --> Q
    E --> Q
```

### Prototype module map

| Component | Implementation |
|---|---|
| Configuration and session input | `config.py`, `ingestion.py` |
| Frame sampling and motion gate | `video_pipeline.py` |
| Telemetry parsing and synchronization | `telemetry_pipeline.py` |
| Detection and persistent track association | `vision_tracker.py` |
| Rule evaluation and snapshots | `rules_engine.py` |
| Scene descriptions | `captioner.py` |
| SQLite index and query methods | `storage.py` |
| Orchestration and CLI | `main.py` |
| Local upload, search, session API, and Q&A | `server.py`, `analyst.py` |
| Reports and annotated output | `reporter.py` |

## Frame index contract

The `frames` table is the sampled-frame timeline. It includes the source frame
index, elapsed video time in seconds, motion score/state, telemetry status and
optional aligned telemetry JSON, plus an optional generated caption. `detections`
contains one row per detected object with class, confidence, track ID, timestamp,
and bounding-box coordinates.

The supported query behavior is:

- **Object:** exact class match, case-insensitive.
- **Time:** optional inclusive `start_sec` and `end_sec` bounds.
- **Combined:** object and time predicates can be used together.
- **Captions:** separate text/time search over non-empty captions.
- **Empty frames:** remain visible in the activity timeline even when no object
  row exists.
- **Invalid range:** `start_sec > end_sec` returns a clear validation error.

Example CLI queries:

```powershell
python .\main.py --search-object person --from-time 10 --to-time 25
python .\main.py --search-caption road --from-time 10 --to-time 25
```

## Test cases and acceptance criteria

Run the automated tests with:

```powershell
python -m unittest discover -s tests -v
```

| Case | Expected behavior | Automated coverage |
|---|---|---|
| Empty sampled frame | Activity index includes it with zero detections | `test_activity_keeps_frames_without_detections` |
| Object/time query | Returns only matching class rows inside inclusive bounds | `test_detection_search_filters_by_class_and_time` |
| Invalid time range | Rejects a start time later than the end time | `test_search_rejects_reversed_time_range` |
| Caption query | Searches caption text and time without treating it as a detection | `test_caption_search_filters_text_and_time` |
| Session ordering | Finds the latest inserted session without `created_at` | `test_latest_session_uses_row_order_without_created_at` |
| Configured restricted zone | Emits a high-severity entry and saves a snapshot | `test_restricted_zone_entry_saves_evidence` |

The sample-data acceptance run should create a completed SQLite session, indexed
sampled frames and detections, an annotated video, and HTML/Markdown/JSON reports.
No security alert or alert clip is expected unless an actual configured rule is
triggered; missing zone polygons must be reported rather than silently assumed.
