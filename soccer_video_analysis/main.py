from __future__ import annotations

import argparse
import copy
from pathlib import Path

if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from soccer_video_analysis.debug_visualizer import DebugVisualizer
from soccer_video_analysis.detector import build_detector
from soccer_video_analysis.field_heatmap import FieldHeatmapWriter, OllamaFieldPositionInferer
from soccer_video_analysis.jersey_number_reader import build_jersey_reader
from soccer_video_analysis.output_writer import write_player_summary, write_sampled_frames, write_touch_events
from soccer_video_analysis.touch_detector import TouchCandidate, TouchDetector
from soccer_video_analysis.utils import (
    LOGGER,
    PlayerStats,
    ProgressBar,
    TouchEvent,
    configure_logging,
    deep_update,
    ensure_dir,
    load_config,
    resolve_device,
)
from soccer_video_analysis.video_loader import VideoFrameSampler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Soccer video ball-touch analysis prototype")
    parser.add_argument("--config", default="soccer_video_analysis/config.yaml")
    parser.add_argument("--input-video", required=True)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--sample-interval-seconds", type=float)
    parser.add_argument("--debug", type=str_to_bool)
    parser.add_argument("--touch-distance-threshold", type=float)
    parser.add_argument("--touch-overlap-threshold", type=float)
    parser.add_argument("--device")
    parser.add_argument("--jersey-reader", choices=["tesseract_optional", "ollama_vlm", "unknown"])
    parser.add_argument("--ollama-model")
    parser.add_argument("--generate-field-heatmaps", type=str_to_bool)
    parser.add_argument("--field-vlm-model")
    parser.add_argument("--max-sampled-frames", type=int, help="Optional development/test limit.")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return value.lower() in {"1", "true", "yes", "y", "on"}


def config_from_args(args: argparse.Namespace) -> dict:
    return {
        "video": {
            "sample_interval_seconds": args.sample_interval_seconds,
            "max_sampled_frames": args.max_sampled_frames,
        },
        "model": {"device": args.device},
        "jersey_number": {
            "reader_type": args.jersey_reader,
            "ollama_model": args.ollama_model,
        },
        "field_heatmap": {
            "enabled": args.generate_field_heatmaps,
            "model": args.field_vlm_model,
        },
        "touch_detection": {
            "distance_threshold_pixels": args.touch_distance_threshold,
            "overlap_threshold": args.touch_overlap_threshold,
        },
        "debug": {"save_touch_frames": args.debug},
        "output": {"output_dir": args.output_dir},
    }


def player_identity(player, unknown_label: str = "unknown") -> str:
    if player.jersey_number and player.jersey_number != unknown_label:
        return player.jersey_number
    return unknown_label


def should_count_event(
    candidate: TouchCandidate,
    identity: str,
    timestamp_seconds: float,
    last_events: dict[str, tuple[float, object]],
    deduplicate: bool,
    unknown_label: str,
    sample_interval: float,
) -> bool:
    if not deduplicate or identity == unknown_label:
        return True
    previous = last_events.get(identity)
    if previous is None:
        return True
    previous_time, previous_ball_bbox = previous
    within_window = timestamp_seconds - previous_time <= max(sample_interval, 0.001)
    if not within_window:
        return True

    old_center = previous_ball_bbox.center
    new_center = candidate.ball.bbox.center
    separation = ((old_center[0] - new_center[0]) ** 2 + (old_center[1] - new_center[1]) ** 2) ** 0.5
    return separation > candidate.ball.bbox.width * 4 + 20


def update_seen_stats(stats: dict[str, PlayerStats], identity: str, player, timestamp: str, note: str) -> None:
    item = stats.setdefault(identity, PlayerStats(jersey_number=identity))
    if item.first_seen_timestamp is None:
        item.first_seen_timestamp = timestamp
    item.last_seen_timestamp = timestamp
    item.num_frames_seen += 1
    item.jersey_confidences.append(player.jersey_confidence)
    if note:
        item.confidence_notes.add(note)


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    config_path = Path(args.config)
    config = load_config(config_path) if config_path.exists() else {}
    config = deep_update(copy.deepcopy(config), config_from_args(args))

    output_dir = ensure_dir(config.get("output", {}).get("output_dir", args.output_dir))
    debug_dir = ensure_dir(output_dir / "debug_frames")
    device = resolve_device(config.get("model", {}).get("device", "auto"))
    LOGGER.info("Using device: %s", device)

    sample_interval = float(config.get("video", {}).get("sample_interval_seconds", 3))
    sampler = VideoFrameSampler(args.input_video, sample_interval_seconds=sample_interval)
    detector = build_detector(config, device)
    jersey_reader = build_jersey_reader(config)
    touch_cfg = config.get("touch_detection", {})
    touch_detector = TouchDetector(
        distance_threshold_pixels=float(touch_cfg.get("distance_threshold_pixels", 50)),
        overlap_threshold=float(touch_cfg.get("overlap_threshold", 0.05)),
        ambiguity_margin=float(touch_cfg.get("ambiguity_margin", 0.12)),
    )
    debug_enabled = bool(config.get("debug", {}).get("save_touch_frames", False))
    visualizer = DebugVisualizer(debug_dir, enabled=debug_enabled)
    field_cfg = config.get("field_heatmap", {})
    field_heatmap_enabled = bool(field_cfg.get("enabled", False))
    field_inferer = None
    field_writer = None
    if field_heatmap_enabled:
        field_inferer = OllamaFieldPositionInferer(
            model_name=field_cfg.get("model", "gemma4:latest"),
            endpoint=field_cfg.get("ollama_endpoint", "http://127.0.0.1:11434/api/chat"),
            timeout_seconds=float(field_cfg.get("timeout_seconds", 180)),
            keep_alive=field_cfg.get("keep_alive", "10m"),
            min_confidence=float(field_cfg.get("min_confidence", 0.25)),
            num_predict=int(field_cfg.get("num_predict", 1600)),
        )
        field_writer = FieldHeatmapWriter(
            canvas_width=int(field_cfg.get("canvas_width", 1200)),
            canvas_height=int(field_cfg.get("canvas_height", 800)),
            heat_radius=int(field_cfg.get("heat_radius", 45)),
        )
        LOGGER.info("Field heatmaps enabled with VLM model: %s", field_cfg.get("model", "gemma4:latest"))

    unknown_label = config.get("jersey_number", {}).get("unknown_label", "unknown")
    stats: dict[str, PlayerStats] = {}
    touch_events: list[TouchEvent] = []
    sampled_rows: list[dict] = []
    last_counted_events: dict[str, tuple[float, object]] = {}
    event_number = 1
    max_sampled_frames = config.get("video", {}).get("max_sampled_frames")
    progress = ProgressBar(
        total=sampler.estimated_sample_count(max_sampled_frames),
        label="Processing sampled frames",
        enabled=not args.verbose,
    )

    try:
        for sampled_frame in sampler.iter_frames(max_sampled_frames):
            detections = detector.detect(sampled_frame.image)
            sampled_rows.append(
                {
                    "frame_index": sampled_frame.frame_index,
                    "timestamp_seconds": f"{sampled_frame.timestamp_seconds:.3f}",
                    "timestamp_hhmmss": sampled_frame.timestamp_hhmmss,
                    "num_players_detected": len(detections.players),
                    "num_balls_detected": len(detections.balls),
                    "notes": "; ".join(detections.notes),
                }
            )
            players = detections.players
            if field_inferer is not None and field_writer is not None:
                field_positions = field_inferer.infer(sampled_frame, detections)
                field_writer.add_positions(field_positions)

            candidates = touch_detector.detect(players, detections.balls)
            for candidate in candidates:
                jersey, jersey_confidence, note = jersey_reader.read(sampled_frame.image, candidate.player)
                candidate.player.jersey_number = jersey
                candidate.player.jersey_confidence = jersey_confidence
                identity = player_identity(candidate.player, unknown_label=unknown_label)
                count_event = should_count_event(
                    candidate,
                    identity,
                    sampled_frame.timestamp_seconds,
                    last_counted_events,
                    deduplicate=bool(touch_cfg.get("deduplicate_adjacent_frames", True)),
                    unknown_label=unknown_label,
                    sample_interval=sample_interval,
                )
                if not count_event:
                    stats[identity].confidence_notes.add("deduplicated_adjacent_touch")
                    continue

                event_id = f"event_{event_number:05d}"
                update_seen_stats(stats, identity, candidate.player, sampled_frame.timestamp_hhmmss, note)
                debug_path = visualizer.save(
                    sampled_frame.image,
                    sampled_frame.frame_index,
                    sampled_frame.timestamp_hhmmss,
                    players,
                    detections.balls,
                    candidate,
                    event_id,
                )
                event = TouchEvent(
                    event_id=event_id,
                    timestamp_seconds=sampled_frame.timestamp_seconds,
                    timestamp_hhmmss=sampled_frame.timestamp_hhmmss,
                    frame_index=sampled_frame.frame_index,
                    jersey_number=identity,
                    player_bbox=candidate.player.bbox,
                    ball_bbox=candidate.ball.bbox,
                    touch_confidence=candidate.confidence,
                    touch_reason=candidate.reason,
                    is_ambiguous=candidate.is_ambiguous,
                    debug_frame_path=debug_path,
                )
                touch_events.append(event)
                stats[identity].touch_count += 1
                stats[identity].touch_confidences.append(candidate.confidence)
                stats[identity].touch_timestamps.append(sampled_frame.timestamp_hhmmss)
                if candidate.is_ambiguous:
                    stats[identity].confidence_notes.add("ambiguous_touch")
                last_counted_events[identity] = (sampled_frame.timestamp_seconds, candidate.ball.bbox)
                event_number += 1

            if detections.notes:
                LOGGER.debug(
                    "Frame %s at %s: %s",
                    sampled_frame.frame_index,
                    sampled_frame.timestamp_hhmmss,
                    ", ".join(detections.notes),
                )
            progress.update()
    finally:
        progress.close()

    player_csv = write_player_summary(stats, output_dir)
    event_csv = write_touch_events(touch_events, output_dir)
    sampled_csv = write_sampled_frames(sampled_rows, output_dir)
    LOGGER.info("Wrote %s", player_csv)
    LOGGER.info("Wrote %s", event_csv)
    LOGGER.info("Wrote %s", sampled_csv)
    if field_writer is not None:
        heatmap_dir = output_dir / field_cfg.get("output_subdir", "field_heatmaps")
        heatmap_paths = field_writer.write(heatmap_dir)
        for name, path in heatmap_paths.items():
            LOGGER.info("Wrote %s: %s", name, path)
    LOGGER.info("Detected %s touch event(s)", len(touch_events))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
