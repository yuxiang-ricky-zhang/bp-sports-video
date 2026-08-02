from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from soccer_video_analysis.cloud_vlm import TokenUsageTracker, build_cloud_vlm_client
from soccer_video_analysis.debug_visualizer import DebugVisualizer
from soccer_video_analysis.detector import build_detector
from soccer_video_analysis.field_heatmap import FieldHeatmapWriter, OllamaFieldPositionInferer
from soccer_video_analysis.frame_vlm_analyzer import CloudFrameVLMAnalyzer
from soccer_video_analysis.jersey_number_reader import build_jersey_reader
from soccer_video_analysis.output_writer import write_player_summary, write_sampled_frames, write_touch_events
from soccer_video_analysis.runtime_monitor import ProcessingTimer, ResourceMonitor, RuntimeCheckpoint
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
    parser.add_argument("--start-timestamp-seconds", type=float)
    parser.add_argument("--start-timestamp-hhmmss")
    parser.add_argument("--end-timestamp-seconds", type=float)
    parser.add_argument("--end-timestamp-hhmmss")
    parser.add_argument("--start-minute", type=float)
    parser.add_argument("--end-minute", type=float)
    parser.add_argument("--timeframe-minutes", help="Optional analysis range as t1,t2 in minutes, for example 12.5,18.")
    parser.add_argument("--debug", type=str_to_bool)
    parser.add_argument("--touch-distance-threshold", type=float)
    parser.add_argument("--touch-overlap-threshold", type=float)
    parser.add_argument("--device")
    parser.add_argument("--model-name")
    parser.add_argument("--jersey-reader", choices=["tesseract_optional", "ollama_vlm", "cloud_vlm", "unknown"])
    parser.add_argument("--ollama-model")
    parser.add_argument("--vlm-mode", choices=["ollama", "cloud"])
    parser.add_argument("--vlm-provider")
    parser.add_argument("--vlm-model")
    parser.add_argument("--vlm-api-base")
    parser.add_argument("--vlm-env-file")
    parser.add_argument("--vlm-timeout-seconds", type=float)
    parser.add_argument("--generate-field-heatmaps", type=str_to_bool)
    parser.add_argument("--field-vlm-model")
    parser.add_argument("--max-sampled-frames", type=int, help="Optional development/test limit.")
    parser.add_argument("--resume", type=str_to_bool)
    parser.add_argument("--checkpoint-every-frames", type=int)
    parser.add_argument("--resource-monitor", type=str_to_bool)
    parser.add_argument("--resource-sample-interval-seconds", type=float)
    parser.add_argument("--resource-monitor-gpu", type=str_to_bool)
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
            "start_timestamp_seconds": args.start_timestamp_seconds,
            "start_timestamp_hhmmss": args.start_timestamp_hhmmss,
            "end_timestamp_seconds": args.end_timestamp_seconds,
            "end_timestamp_hhmmss": args.end_timestamp_hhmmss,
            "start_minute": args.start_minute,
            "end_minute": args.end_minute,
            "timeframe_minutes": args.timeframe_minutes,
        },
        "model": {
            "device": args.device,
            "model_name": args.model_name,
        },
        "vlm": {
            "mode": args.vlm_mode,
            "provider": args.vlm_provider,
            "model": args.vlm_model,
            "api_base": args.vlm_api_base,
            "env_file": args.vlm_env_file,
            "timeout_seconds": args.vlm_timeout_seconds,
        },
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
        "runtime": {
            "resume": args.resume,
            "checkpoint_every_frames": args.checkpoint_every_frames,
            "resource_monitor": args.resource_monitor,
            "resource_sample_interval_seconds": args.resource_sample_interval_seconds,
            "resource_monitor_gpu": args.resource_monitor_gpu,
        },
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


def parse_hhmmss(value: str) -> float:
    parts = value.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Expected HH:MM:SS, got {value!r}")
    hours, minutes, seconds = parts
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def parse_timeframe_minutes(value: str) -> tuple[float, float]:
    clean = value.strip().strip("[]()")
    parts = [part.strip() for part in clean.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected timeframe as t1,t2 minutes, got {value!r}")
    start_minute = float(parts[0])
    end_minute = float(parts[1])
    if start_minute < 0 or end_minute < start_minute:
        raise ValueError("timeframe minutes must satisfy 0 <= t1 <= t2")
    return start_minute, end_minute


def resolve_video_time_window(video_cfg: dict) -> tuple[float, float | None]:
    start_timestamp_seconds = float(video_cfg.get("start_timestamp_seconds") or 0.0)
    end_timestamp_seconds = (
        None
        if video_cfg.get("end_timestamp_seconds") is None
        else float(video_cfg.get("end_timestamp_seconds"))
    )

    if video_cfg.get("start_timestamp_hhmmss"):
        start_timestamp_seconds = parse_hhmmss(str(video_cfg["start_timestamp_hhmmss"]))
    if video_cfg.get("end_timestamp_hhmmss"):
        end_timestamp_seconds = parse_hhmmss(str(video_cfg["end_timestamp_hhmmss"]))

    if video_cfg.get("start_minute") is not None:
        start_timestamp_seconds = float(video_cfg["start_minute"]) * 60.0
    if video_cfg.get("end_minute") is not None:
        end_timestamp_seconds = float(video_cfg["end_minute"]) * 60.0

    if video_cfg.get("timeframe_minutes"):
        start_minute, end_minute = parse_timeframe_minutes(str(video_cfg["timeframe_minutes"]))
        start_timestamp_seconds = start_minute * 60.0
        end_timestamp_seconds = end_minute * 60.0

    if end_timestamp_seconds is not None and end_timestamp_seconds < start_timestamp_seconds:
        raise ValueError("End timestamp must be greater than or equal to start timestamp")
    return start_timestamp_seconds, end_timestamp_seconds


def main() -> int:
    run_start = time.perf_counter()
    args = parse_args()
    configure_logging(args.verbose)

    config_path = Path(args.config)
    config = load_config(config_path) if config_path.exists() else {}
    config = deep_update(copy.deepcopy(config), config_from_args(args))

    output_dir = ensure_dir(config.get("output", {}).get("output_dir", args.output_dir))
    debug_dir = ensure_dir(output_dir / "debug_frames")
    device = resolve_device(config.get("model", {}).get("device", "cpu"))
    LOGGER.info("Using device: %s", device)

    video_cfg = config.get("video", {})
    sample_interval = float(video_cfg.get("sample_interval_seconds", 3))
    start_timestamp_seconds, end_timestamp_seconds = resolve_video_time_window(video_cfg)
    sampler = VideoFrameSampler(
        args.input_video,
        sample_interval_seconds=sample_interval,
        start_timestamp_seconds=start_timestamp_seconds,
        end_timestamp_seconds=end_timestamp_seconds,
    )
    vlm_cfg = config.get("vlm", {})
    vlm_mode = str(vlm_cfg.get("mode", "cloud")).lower()
    jersey_cfg = config.get("jersey_number", {})
    jersey_reader_type = str(jersey_cfg.get("reader_type", "tesseract_optional")).lower()
    cloud_vlm_enabled = vlm_mode == "cloud" or jersey_reader_type == "cloud_vlm"
    token_tracker = TokenUsageTracker()
    cloud_frame_analyzer = None
    jersey_reader = None
    if cloud_vlm_enabled:
        cloud_client = build_cloud_vlm_client(config, tracker=token_tracker)
        try:
            cloud_client.validate_configuration()
        except ValueError as exc:
            LOGGER.error("%s", exc)
            return 2
        cloud_frame_analyzer = CloudFrameVLMAnalyzer(
            client=cloud_client,
            min_confidence=float(jersey_cfg.get("min_confidence", 0.75)),
            visibility_min_confidence=float(jersey_cfg.get("visibility_min_confidence", 0.75)),
            field_min_confidence=float(config.get("field_heatmap", {}).get("min_confidence", 0.25)),
            unknown_label=jersey_cfg.get("unknown_label", "unknown"),
            max_output_tokens=int(vlm_cfg.get("max_output_tokens", 2200)),
        )
        LOGGER.info(
            "Using cloud VLM mode: provider=%s model=%s",
            cloud_client.provider,
            cloud_client.model,
        )
    else:
        jersey_reader = build_jersey_reader(config)
    detector = build_detector(config, device)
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
        if not cloud_vlm_enabled:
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
        if cloud_vlm_enabled:
            LOGGER.info("Field heatmaps enabled with cloud VLM frame analysis.")
        else:
            LOGGER.info("Field heatmaps enabled with VLM model: %s", field_cfg.get("model", "gemma4:latest"))

    unknown_label = config.get("jersey_number", {}).get("unknown_label", "unknown")
    runtime_cfg = config.get("runtime", {})
    resume_enabled = bool(runtime_cfg.get("resume", True))
    if (start_timestamp_seconds > 0 or end_timestamp_seconds is not None) and args.resume is None:
        resume_enabled = False
        LOGGER.info("Manual time window provided; checkpoint resume disabled for this run.")
    checkpoint = RuntimeCheckpoint(output_dir, enabled=resume_enabled)
    state = checkpoint.load()
    stats: dict[str, PlayerStats] = state.stats
    touch_events: list[TouchEvent] = state.touch_events
    sampled_rows: list[dict] = state.sampled_rows
    last_counted_events: dict[str, tuple[float, object]] = state.last_counted_events
    event_number = state.event_number
    completed_frame_indices = state.completed_frame_indices
    token_tracker.records = state.token_usage_records
    if field_writer is not None and state.field_positions:
        field_writer.add_positions(state.field_positions)

    max_sampled_frames = config.get("video", {}).get("max_sampled_frames")
    progress = ProgressBar(
        total=sampler.estimated_sample_count(max_sampled_frames),
        label="Processing sampled frames",
        enabled=not args.verbose,
    )
    monitor = ResourceMonitor(
        output_dir,
        sample_interval_seconds=float(runtime_cfg.get("resource_sample_interval_seconds", 5.0)),
        enabled=bool(runtime_cfg.get("resource_monitor", True)),
        monitor_gpu=bool(runtime_cfg.get("resource_monitor_gpu", False)),
    )
    processing_timer = ProcessingTimer(output_dir, records=state.processing_records)
    checkpoint_every_frames = max(1, int(runtime_cfg.get("checkpoint_every_frames", 1)))
    processed_since_checkpoint = 0
    interrupted = False
    resource_summary = monitor.summary()

    monitor.start()
    try:
        for sampled_frame in sampler.iter_frames(max_sampled_frames):
            if sampled_frame.frame_index in completed_frame_indices:
                progress.update()
                continue

            frame_start = time.perf_counter()
            detection_start = time.perf_counter()
            detections = detector.detect(sampled_frame.image)
            detection_seconds = time.perf_counter() - detection_start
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

            touch_start = time.perf_counter()
            candidates = touch_detector.detect(players, detections.balls)
            touch_seconds = time.perf_counter() - touch_start
            frame_analysis = None
            vlm_seconds = 0.0
            if cloud_frame_analyzer is not None and (field_heatmap_enabled or candidates):
                vlm_start = time.perf_counter()
                frame_analysis = cloud_frame_analyzer.analyze(
                    sampled_frame,
                    detections,
                    candidates,
                    include_field_positions=field_writer is not None,
                )
                vlm_seconds += time.perf_counter() - vlm_start
                if field_writer is not None:
                    field_writer.add_positions(frame_analysis.field_positions)
                    state.field_positions.extend(frame_analysis.field_positions)
            elif field_inferer is not None and field_writer is not None:
                vlm_start = time.perf_counter()
                field_positions = field_inferer.infer(sampled_frame, detections)
                vlm_seconds += time.perf_counter() - vlm_start
                field_writer.add_positions(field_positions)
                state.field_positions.extend(field_positions)

            touch_event_start = time.perf_counter()
            touch_events_before = len(touch_events)
            for candidate_index, candidate in enumerate(candidates, start=1):
                if frame_analysis is not None:
                    jersey_read = frame_analysis.jersey_reads.get(candidate_index)
                    if jersey_read is None:
                        jersey, jersey_confidence, note = unknown_label, 0.0, "cloud_vlm_no_jersey_read"
                    else:
                        jersey = jersey_read.jersey_number
                        jersey_confidence = jersey_read.confidence
                        note = jersey_read.note
                elif jersey_reader is not None:
                    jersey, jersey_confidence, note = jersey_reader.read(sampled_frame.image, candidate.player)
                else:
                    jersey, jersey_confidence, note = unknown_label, 0.0, "jersey_reader_unavailable"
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
            touch_seconds += time.perf_counter() - touch_event_start

            if detections.notes:
                LOGGER.debug(
                    "Frame %s at %s: %s",
                    sampled_frame.frame_index,
                    sampled_frame.timestamp_hhmmss,
                    ", ".join(detections.notes),
                )
            completed_frame_indices.add(sampled_frame.frame_index)
            state.last_completed_frame_index = sampled_frame.frame_index
            state.last_completed_timestamp_seconds = sampled_frame.timestamp_seconds
            state.last_completed_timestamp_hhmmss = sampled_frame.timestamp_hhmmss
            state.event_number = event_number
            processing_timer.add_frame(
                frame_index=sampled_frame.frame_index,
                timestamp_seconds=sampled_frame.timestamp_seconds,
                timestamp_hhmmss=sampled_frame.timestamp_hhmmss,
                total_seconds=time.perf_counter() - frame_start,
                detection_seconds=detection_seconds,
                vlm_seconds=vlm_seconds,
                touch_seconds=touch_seconds,
                num_players_detected=len(detections.players),
                num_balls_detected=len(detections.balls),
                num_touch_candidates=len(candidates),
                num_touch_events_added=len(touch_events) - touch_events_before,
            )
            processed_since_checkpoint += 1
            if processed_since_checkpoint >= checkpoint_every_frames:
                checkpoint.save(state)
                processed_since_checkpoint = 0
            progress.update()
    except KeyboardInterrupt:
        interrupted = True
        LOGGER.warning("Interrupted; writing partial outputs and checkpoint before exit.")
    finally:
        progress.close()
        state.event_number = event_number
        checkpoint.save(state)
        monitor.stop()
        resource_summary = monitor.summary()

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
    resource_paths = monitor.write_reports()
    for name, path in resource_paths.items():
        LOGGER.info("Wrote %s: %s", name, path)
    processing_paths = processing_timer.write_reports(
        resource_summary=resource_summary,
        run_wall_clock_seconds=time.perf_counter() - run_start,
    )
    for name, path in processing_paths.items():
        LOGGER.info("Wrote %s: %s", name, path)
    token_paths = token_tracker.write_reports(output_dir)
    for name, path in token_paths.items():
        LOGGER.info("Wrote %s: %s", name, path)
    LOGGER.info("Detected %s touch event(s)", len(touch_events))
    if interrupted:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
