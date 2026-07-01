# Soccer Video Ball-Touch Analysis App

## Context

I am building a Python-based video analysis app for soccer match recordings.

The input videos are side-field or side-court recordings of soccer matches.

Important constraints:

- The camera angle is not fixed and may change during the recording.
- The camera may not capture the full field at all times.
- Players may enter and leave the frame frequently.
- Because of partial field coverage and camera movement, long-term player tracking may be unreliable.
- CUDA is available on the machine and should be used when possible.

Build a modular working prototype that samples video frames, detects players and the soccer ball, identifies player jersey numbers when visible, estimates ball touches, and outputs CSV summaries.

---

## Main Requirements

### 1. Video Frame Sampling

- Read an input video file.
- Sample one frame every `N` seconds.
- Make the sampling interval configurable.
- Default sampling interval: `5` seconds.
- Allow typical values such as `3`, `4`, or `5` seconds.
- For each sampled frame, record:
  - frame index
  - timestamp in seconds
  - timestamp in `HH:MM:SS` format

---

### 2. Object Detection

For each sampled frame:

- Detect all soccer players visible in the frame.
- Detect the soccer ball.
- Return bounding boxes, confidence scores, and class labels.
- Use CUDA acceleration when available.
- Automatically fall back to CPU if CUDA is unavailable.

The code should be structured so the detection model can be swapped later.

---

### 3. Jersey Number Recognition

For each detected player:

- Attempt to identify the player's jersey number when visible.
- Do not assume one specific method for this.
- Structure this as a generic digit / jersey-number recognition module.
- The implementation should allow different recognition approaches or models to be plugged in later.
- If the jersey number is not readable, mark the player as `unknown`.
- Do not confidently merge an `unknown` player with a known jersey number unless there is strong evidence.

Important:

- Do not hard-code jersey numbers.
- Do not rely on long-term tracking as the main way to identify players.
- Jersey number recognition should be the main player identity signal when available.

---

### 4. Short-Window Tracking Only

Tracking may be challenging because:

- the camera may move,
- the full field may not be visible,
- players may leave and re-enter the frame,
- the same player may appear in disconnected segments.

Therefore:

- Use tracking only within a short local window of nearby sampled frames.
- Do not assume stable full-video tracking.
- Make the tracking window configurable, for example:
  - current frame only
  - previous 1 sampled frame
  - previous 2 sampled frames
- Use short-window tracking mainly to reduce duplicate touch counts and stabilize detections.
- Long-term player identity should come from jersey number recognition, not from track ID alone.

---

### 5. Ball-Touch Detection

For each sampled frame:

- Determine whether a player touched or likely touched the ball.
- A ball touch can be estimated using:
  - distance between the ball and player bounding box
  - distance between the ball and estimated player foot area
  - overlap between the ball box and player box
  - configurable proximity thresholds
- Prefer conservative touch counting.
- If multiple players are close to the ball, handle ambiguity explicitly.
- Store ambiguity in the output rather than forcing a confident assignment.

Avoid double-counting:

- If the same jersey number appears to be touching the ball across adjacent sampled frames within the short tracking window, count it as one touch event unless the ball clearly separates and returns.
- Make this de-duplication behavior configurable.

---

### 6. Output Tables

Generate a player-level CSV table with one row per identified player.

Required columns:

- `jersey_number`
- `touch_count`
- `first_seen_timestamp`
- `last_seen_timestamp`
- `num_frames_seen`
- `avg_jersey_confidence`
- `avg_touch_confidence`
- `confidence_notes`

For unknown players:

- Include an `unknown` category.
- If useful, separate unknown players by short-window track ID, such as:
  - `unknown_track_001`
  - `unknown_track_002`

Also generate a touch-event-level CSV with one row per detected touch event.

Required columns:

- `event_id`
- `timestamp_seconds`
- `timestamp_hhmmss`
- `frame_index`
- `jersey_number`
- `player_bbox`
- `ball_bbox`
- `touch_confidence`
- `touch_reason`
- `is_ambiguous`
- `debug_frame_path`

---

### 7. Debug Outputs

Add an optional debug mode.

When debug mode is enabled:

- Save sampled frames where a ball touch is detected.
- Draw bounding boxes around:
  - players
  - soccer ball
  - player credited with the touch
- Label players with:
  - jersey number if recognized
  - confidence score
  - short-window track ID if available
- Highlight ambiguous touch cases.
- Save debug frames to an output folder.
- Include the saved debug frame path in the touch-event CSV.

---

## CUDA / Performance Requirements

- Use CUDA when available.
- Automatically fall back to CPU if CUDA is unavailable.
- Log which device is being used.
- Prefer PyTorch-compatible models.
- Avoid loading models repeatedly inside frame loops.
- Batch inference where reasonable, but keep the first prototype simple and readable.

---

## Suggested Code Structure

Create a clean modular project with files such as:

```text
soccer_video_analysis/
  main.py
  config.yaml
  video_loader.py
  detector.py
  jersey_number_reader.py
  short_window_tracker.py
  touch_detector.py
  output_writer.py
  debug_visualizer.py
  utils.py
  requirements.txt
  README.md
```

---

## CLI Requirements

`main.py` should support command-line arguments such as:

```bash
python main.py \
  --input-video path/to/video.mp4 \
  --output-dir outputs/ \
  --sample-interval-seconds 5 \
  --debug true \
  --touch-distance-threshold 50 \
  --touch-overlap-threshold 0.05 \
  --tracking-window-frames 2 \
  --device cuda
```

CLI arguments should override values in `config.yaml`.

---

## Configuration

Create a `config.yaml` with parameters such as:

```yaml
video:
  sample_interval_seconds: 5

model:
  device: cuda
  player_detection_confidence: 0.4
  ball_detection_confidence: 0.3

jersey_number:
  min_confidence: 0.5
  unknown_label: unknown

tracking:
  tracking_window_frames: 2
  use_short_window_tracking: true

touch_detection:
  distance_threshold_pixels: 50
  overlap_threshold: 0.05
  deduplicate_adjacent_frames: true

debug:
  save_touch_frames: true
  draw_bounding_boxes: true
```

---

## Implementation Notes

- Use conda env '/rightofwai/rightofwai/homes/yz325/miniconda3/envs/bp', install any missing packages that you will need

- Use the video '/rightofwai/rightofwai/homes/yz325/bp/sj_videos/2009-tsjfc-v-alexandria-mls-next-2026-03-07.mp4' for testing

The first version does not need to be perfect.

Prioritize a working, modular prototype.

Make each model component replaceable.

Include clear placeholder interfaces where stronger models can be added later.

Add comments explaining assumptions and limitations.

Handle cases where:

- no players are detected
- no ball is detected
- multiple balls are detected
- jersey number is unreadable
- multiple players are close to the ball
- CUDA is requested but unavailable


---

## Expected Deliverables

Please generate:

1. A working Python project with the proposed structure.
2. A `README.md` explaining setup and usage.
3. A `requirements.txt`.
4. A sample `config.yaml`.
5. Modular Python files implementing the pipeline.
6. CSV outputs:
   - player-level touch summary
   - touch-event-level log
7. Optional debug frames when debug mode is enabled.

The prototype should be runnable from the command line and should be easy to extend with better detection, jersey-number recognition, tracking, and touch-detection models later.