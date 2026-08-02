# Soccer Video Ball-Touch Analysis Prototype

This is a modular Python prototype for sampling soccer video frames, detecting players and the ball, conservatively estimating touches, and writing CSV outputs.

## Setup

Use the requested conda environment:

```bash
/rightofwai/rightofwai/homes/yz325/miniconda3/envs/bp/bin/python -m pip install -r soccer_video_analysis/requirements.txt
```

Jersey OCR uses `pytesseract` plus the `tesseract` binary. The Python package is listed in `requirements.txt`; the binary can be installed with conda:

```bash
/rightofwai/rightofwai/homes/yz325/miniconda3/bin/conda install -y -n bp -c conda-forge tesseract pytesseract
```

Without the binary, the jersey module returns `unknown` labels through the same replaceable interface.

The repo keeps empty local folders for runtime data:

- `models/`: local YOLO weights such as `models/yolo11n.pt`.
- `sj_videos/`: input videos.
- `outputs/` or `outputs_cloud_vlm/`: generated CSVs, debug frames, checkpoints, heatmaps, and usage reports.

The actual files inside those folders are ignored by git.

## Run

The default path is CPU-only object detection plus cloud VLM calls. Fill in `.env` first:

```bash
GEMINI_API_KEY=your-key-here
```

Then run:

```bash
/rightofwai/rightofwai/homes/yz325/miniconda3/envs/bp/bin/python soccer_video_analysis/main.py \
  --input-video sj_videos/2009-tsjfc-v-alexandria-mls-next-2026-03-07.mp4 \
  --output-dir outputs_cloud_vlm \
  --sample-interval-seconds 3 \
  --debug true \
  --generate-field-heatmaps true
```

Cloud mode sends one annotated full frame per sampled frame when VLM work is needed, so field-position inference and all touched-player jersey reads for that frame are answered in one API call.

## Docker

Build the CPU-only image:

```bash
docker build -t soccer-video-analysis:cpu .
```

Run it with your local `.env`, video folder, and output folder mounted into the container:

```bash
docker run --rm \
  --env-file .env \
  -v "$PWD/sj_videos:/data/videos:ro" \
  -v "$PWD/models:/app/models:ro" \
  -v "$PWD/outputs_cloud_vlm:/data/outputs" \
  soccer-video-analysis:cpu \
  --input-video /data/videos/2009-tsjfc-v-alexandria-mls-next-2026-03-07.mp4 \
  --output-dir /data/outputs \
  --sample-interval-seconds 3 \
  --debug true \
  --generate-field-heatmaps true
```

For a minute range:

```bash
docker run --rm \
  --env-file .env \
  -v "$PWD/sj_videos:/data/videos:ro" \
  -v "$PWD/models:/app/models:ro" \
  -v "$PWD/outputs_cloud_vlm:/data/outputs" \
  soccer-video-analysis:cpu \
  --input-video /data/videos/2009-tsjfc-v-alexandria-mls-next-2026-03-07.mp4 \
  --output-dir /data/outputs \
  --timeframe-minutes 12.5,18 \
  --generate-field-heatmaps true
```

The image intentionally does not include `.env`, videos, outputs, debug images, or model weights. The local default expects the YOLO weight at `models/yolo11n.pt`, mounted into Docker at `/app/models/yolo11n.pt`. You can also mount a different model file and point to it with `--model-name`:

```bash
docker run --rm \
  --env-file .env \
  -v "$PWD/sj_videos:/data/videos:ro" \
  -v "$PWD/outputs_cloud_vlm:/data/outputs" \
  -v "$PWD/models/yolo11n.pt:/models/yolo11n.pt:ro" \
  soccer-video-analysis:cpu \
  --input-video /data/videos/2009-tsjfc-v-alexandria-mls-next-2026-03-07.mp4 \
  --output-dir /data/outputs \
  --model-name /models/yolo11n.pt \
  --generate-field-heatmaps true
```

To use local Ollama/GPU mode instead:

```bash
/rightofwai/rightofwai/homes/yz325/miniconda3/envs/bp/bin/python soccer_video_analysis/main.py \
  --input-video sj_videos/2009-tsjfc-v-alexandria-mls-next-2026-03-07.mp4 \
  --output-dir outputs_with_heatmaps \
  --sample-interval-seconds 3 \
  --debug true \
  --device cuda \
  --vlm-mode ollama \
  --jersey-reader ollama_vlm \
  --ollama-model gemma4:latest \
  --generate-field-heatmaps true \
  --field-vlm-model gemma4:latest
```

Token usage is written to:

- `token_usage_samples.csv`
- `token_usage_summary.json`

To switch providers, edit `.env` or use CLI overrides. Gemini uses `GEMINI_API_KEY`. OpenAI-compatible providers use:

```bash
VLM_PROVIDER=openai_compatible
VLM_MODEL=your-vision-model
VLM_API_BASE=https://api.your-provider.com/v1
OPENAI_COMPATIBLE_API_KEY=your-key-here
```

To regenerate heatmap images from saved `field_positions.csv` without rerunning detection or Ollama:

```bash
/rightofwai/rightofwai/homes/yz325/miniconda3/envs/bp/bin/python soccer_video_analysis/regenerate_heatmaps.py \
  --positions-csv outputs_with_heatmaps/field_heatmaps/field_positions.csv \
  --output-dir outputs_with_heatmaps/field_heatmaps
```

For quick testing on a long video:

```bash
/rightofwai/rightofwai/homes/yz325/miniconda3/envs/bp/bin/python soccer_video_analysis/main.py \
  --input-video sj_videos/2009-tsjfc-v-alexandria-mls-next-2026-03-07.mp4 \
  --output-dir outputs_smoke \
  --max-sampled-frames 5 \
  --debug true
```

CLI arguments override `soccer_video_analysis/config.yaml`.

Runs are resumable by default. The pipeline writes:

- `runtime_checkpoint.pkl`: exact local checkpoint used for resume.
- `runtime_checkpoint.json`: human-readable last completed frame/timestamp.
- `resource_usage_samples.csv`: CPU/RAM samples over time. GPU utilization sampling is off by default for CPU/cloud runs; use `--resource-monitor-gpu true` for local GPU experiments.
- `resource_usage_summary.json`: average and peak resource usage for cloud sizing.
- `processing_time_samples.csv`: per-sampled-frame total, detection, VLM, and touch/event timings.
- `processing_time_summary.json`: total/average processing time, throughput, and a CPU VM sizing estimate.

If a run is interrupted, rerun the same command with the same `--output-dir`; completed sampled frames are skipped. To disable resume/checkpointing:

```bash
--resume false
```

You can also start manually from a specific timestamp without using the checkpoint:

```bash
--start-timestamp-hhmmss 00:42:15 --resume false
```

or:

```bash
--start-timestamp-seconds 2535 --resume false
```

If you want to start from the timestamp shown in `runtime_checkpoint.json`, copy its `last_completed_timestamp_hhmmss` value into `--start-timestamp-hhmmss`. For exact no-duplicate resume, prefer the default checkpoint mode because it skips completed frame indices automatically.

To analyze only a portion of the video by minute range:

```bash
--timeframe-minutes 12.5,18
```

Equivalent explicit flags are:

```bash
--start-minute 12.5 --end-minute 18
```

Manual time windows disable checkpoint resume by default unless you explicitly pass `--resume true`.

## Outputs

The output directory contains:

- `sampled_frames.csv`: every sampled frame with frame index, timestamps, counts, and detection notes.
- `player_touch_summary.csv`: one row per known jersey, plus an `unknown` row when OCR cannot read the touched player's jersey.
- `touch_events.csv`: one row per detected touch event.
- `debug_frames/`: sampled touch frames with player, ball, and credited-touch boxes when debug mode is enabled.
- `field_heatmaps/`: when enabled, a white field canvas, two team heatmaps by inferred jersey color, a ball heatmap, and `field_positions.csv`.
- `runtime_checkpoint.json`, `resource_usage_summary.json`, and `resource_usage_samples.csv` for resume/profiling.
- `processing_time_summary.json` and `processing_time_samples.csv` for throughput and VM sizing.
- `token_usage_summary.json` and `token_usage_samples.csv` when cloud VLM mode is used.

## Current Model Assumptions

- Object detection uses Ultralytics YOLO with COCO classes: `person` as player and `sports ball` as ball.
- If YOLO returns multiple sports-ball detections, only the highest-confidence ball is kept for touch detection.
- By default, YOLO runs on CPU and VLM work goes to the configured cloud provider, so a cloud GPU is not required. `processing_time_summary.json` includes a rough VM sizing estimate based on measured CPU and memory usage.
- Jersey recognition runs only for the player credited with a detected touch. In local mode it sends the full detected player crop to Ollama using `gemma4:latest` in two steps: first decide whether the jersey number is clearly visible, then read the number only if visible. In cloud mode it asks for all touched-player jersey reads from the same annotated full-frame request used for field heatmaps. Low-confidence reads become `unknown`. The older Tesseract reader is still available with `--jersey-reader tesseract_optional`.
- Optional field heatmaps send annotated sampled frames to the configured VLM. These are approximate normalized field positions, not calibrated tracking coordinates, because the camera can move and only part of the field may be visible.
- Object tracking is currently disabled because occlusion and moving side-field camera angles made frame-to-frame association unreliable.
- Touches are estimated from ball-to-foot distance, ball-to-player overlap, and configured thresholds. Ambiguous close-player cases are stored as ambiguous instead of forced into a single confident identity.
