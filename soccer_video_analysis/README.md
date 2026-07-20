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

## Run

```bash
/rightofwai/rightofwai/homes/yz325/miniconda3/envs/bp/bin/python soccer_video_analysis/main.py \
  --input-video sj_videos/2009-tsjfc-v-alexandria-mls-next-2026-03-07.mp4 \
  --output-dir outputs \
  --sample-interval-seconds 3 \
  --debug true \
  --touch-distance-threshold 50 \
  --touch-overlap-threshold 0.05 \
  --jersey-reader ollama_vlm \
  --ollama-model gemma4:latest \
  --device cuda
```

To add approximate top-down field heatmaps from Gemma VLM inference:

```bash
/rightofwai/rightofwai/homes/yz325/miniconda3/envs/bp/bin/python soccer_video_analysis/main.py \
  --input-video sj_videos/2009-tsjfc-v-alexandria-mls-next-2026-03-07.mp4 \
  --output-dir outputs_with_heatmaps \
  --sample-interval-seconds 3 \
  --debug true \
  --device cuda \
  --jersey-reader ollama_vlm \
  --ollama-model gemma4:latest \
  --generate-field-heatmaps true \
  --field-vlm-model gemma4:latest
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

## Outputs

The output directory contains:

- `sampled_frames.csv`: every sampled frame with frame index, timestamps, counts, and detection notes.
- `player_touch_summary.csv`: one row per known jersey, plus an `unknown` row when OCR cannot read the touched player's jersey.
- `touch_events.csv`: one row per detected touch event.
- `debug_frames/`: sampled touch frames with player, ball, and credited-touch boxes when debug mode is enabled.
- `field_heatmaps/`: when enabled, a white field canvas, two team heatmaps by inferred jersey color, a ball heatmap, and `field_positions.csv`.

## Current Model Assumptions

- Object detection uses Ultralytics YOLO with COCO classes: `person` as player and `sports ball` as ball.
- If YOLO returns multiple sports-ball detections, only the highest-confidence ball is kept for touch detection.
- Jersey recognition runs only for the player credited with a detected touch. By default it sends the full detected player crop to Ollama using `gemma4:latest` in two steps: first decide whether the jersey number is clearly visible, then read the number only if visible. Both steps require JSON with explicit confidence, and low-confidence reads become `unknown`. The older Tesseract reader is still available with `--jersey-reader tesseract_optional`.
- Optional field heatmaps send annotated sampled frames to `gemma4:latest` through Ollama. These are approximate normalized field positions, not calibrated tracking coordinates, because the camera can move and only part of the field may be visible.
- Object tracking is currently disabled because occlusion and moving side-field camera angles made frame-to-frame association unreliable.
- Touches are estimated from ball-to-foot distance, ball-to-player overlap, and configured thresholds. Ambiguous close-player cases are stored as ambiguous instead of forced into a single confident identity.
