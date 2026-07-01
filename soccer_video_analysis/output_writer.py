from __future__ import annotations

import csv
from pathlib import Path

from soccer_video_analysis.utils import PlayerStats, TouchEvent, ensure_dir


PLAYER_COLUMNS = [
    "jersey_number",
    "touch_count",
    "first_seen_timestamp",
    "last_seen_timestamp",
    "num_frames_seen",
    "avg_jersey_confidence",
    "avg_touch_confidence",
    "touch_timestamps",
    "confidence_notes",
]

TOUCH_COLUMNS = [
    "event_id",
    "timestamp_seconds",
    "timestamp_hhmmss",
    "frame_index",
    "jersey_number",
    "player_bbox",
    "ball_bbox",
    "touch_confidence",
    "touch_reason",
    "is_ambiguous",
    "debug_frame_path",
]

SAMPLED_FRAME_COLUMNS = [
    "frame_index",
    "timestamp_seconds",
    "timestamp_hhmmss",
    "num_players_detected",
    "num_balls_detected",
    "notes",
]


def write_player_summary(stats: dict[str, PlayerStats], output_dir: str | Path) -> Path:
    output = ensure_dir(output_dir) / "player_touch_summary.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PLAYER_COLUMNS)
        writer.writeheader()
        for key in sorted(stats):
            item = stats[key]
            avg_jersey = _avg(item.jersey_confidences)
            avg_touch = _avg(item.touch_confidences)
            writer.writerow(
                {
                    "jersey_number": item.jersey_number,
                    "touch_count": item.touch_count,
                    "first_seen_timestamp": item.first_seen_timestamp or "",
                    "last_seen_timestamp": item.last_seen_timestamp or "",
                    "num_frames_seen": item.num_frames_seen,
                    "avg_jersey_confidence": f"{avg_jersey:.4f}",
                    "avg_touch_confidence": f"{avg_touch:.4f}",
                    "touch_timestamps": "; ".join(item.touch_timestamps),
                    "confidence_notes": "; ".join(sorted(item.confidence_notes)),
                }
            )
    return output


def write_touch_events(events: list[TouchEvent], output_dir: str | Path) -> Path:
    output = ensure_dir(output_dir) / "touch_events.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TOUCH_COLUMNS)
        writer.writeheader()
        for event in events:
            writer.writerow(
                {
                    "event_id": event.event_id,
                    "timestamp_seconds": f"{event.timestamp_seconds:.3f}",
                    "timestamp_hhmmss": event.timestamp_hhmmss,
                    "frame_index": event.frame_index,
                    "jersey_number": event.jersey_number,
                    "player_bbox": event.player_bbox.to_json(),
                    "ball_bbox": event.ball_bbox.to_json(),
                    "touch_confidence": f"{event.touch_confidence:.4f}",
                    "touch_reason": event.touch_reason,
                    "is_ambiguous": event.is_ambiguous,
                    "debug_frame_path": event.debug_frame_path,
                }
            )
    return output


def write_sampled_frames(rows: list[dict], output_dir: str | Path) -> Path:
    output = ensure_dir(output_dir) / "sampled_frames.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SAMPLED_FRAME_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return output


def _avg(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
