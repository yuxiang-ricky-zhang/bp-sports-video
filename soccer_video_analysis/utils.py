from __future__ import annotations

import json
import logging
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml


LOGGER = logging.getLogger("soccer_video_analysis")


@dataclass(frozen=True)
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def foot_point(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, self.y2)

    def expand(self, pixels: float) -> "BBox":
        return BBox(self.x1 - pixels, self.y1 - pixels, self.x2 + pixels, self.y2 + pixels)

    def to_list(self) -> list[float]:
        return [round(self.x1, 2), round(self.y1, 2), round(self.x2, 2), round(self.y2, 2)]

    def to_json(self) -> str:
        return json.dumps(self.to_list())


@dataclass
class Detection:
    bbox: BBox
    confidence: float
    label: str
    class_id: int | None = None
    jersey_number: str = "unknown"
    jersey_confidence: float = 0.0


@dataclass
class SampledFrame:
    image: Any
    frame_index: int
    timestamp_seconds: float
    timestamp_hhmmss: str


@dataclass
class TouchEvent:
    event_id: str
    timestamp_seconds: float
    timestamp_hhmmss: str
    frame_index: int
    jersey_number: str
    player_bbox: BBox
    ball_bbox: BBox
    touch_confidence: float
    touch_reason: str
    is_ambiguous: bool
    debug_frame_path: str = ""


@dataclass
class PlayerStats:
    jersey_number: str
    touch_count: int = 0
    first_seen_timestamp: str | None = None
    last_seen_timestamp: str | None = None
    num_frames_seen: int = 0
    jersey_confidences: list[float] = field(default_factory=list)
    touch_confidences: list[float] = field(default_factory=list)
    touch_timestamps: list[str] = field(default_factory=list)
    confidence_notes: set[str] = field(default_factory=set)


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s")


def deep_update(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        elif value is not None:
            base[key] = value
    return base


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def ensure_dir(path: str | Path) -> Path:
    output = Path(path)
    output.mkdir(parents=True, exist_ok=True)
    return output


def resolve_device(requested_device: str) -> str:
    requested = (requested_device or "auto").lower()
    cuda_available = torch.cuda.is_available()
    if requested in {"cuda", "gpu"} and not cuda_available:
        LOGGER.warning("CUDA was requested but is unavailable; falling back to CPU.")
        return "cpu"
    if requested == "auto":
        return "cuda" if cuda_available else "cpu"
    if requested == "cuda":
        return "cuda"
    return "cpu"


def seconds_to_hhmmss(seconds: float) -> str:
    total = int(round(seconds))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def bbox_iou(a: BBox, b: BBox) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a.area + b.area - inter
    return inter / union if union else 0.0


def bbox_overlap_ratio(a: BBox, b: BBox) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    smaller = min(a.area, b.area)
    return inter / smaller if smaller else 0.0


def point_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


class ProgressBar:
    def __init__(self, total: int | None, label: str = "Processing", enabled: bool = True):
        self.total = total if total and total > 0 else None
        self.label = label
        self.enabled = enabled
        self.current = 0
        self.start_time = time.monotonic()
        self.last_render_time = 0.0
        self.closed = False

    def update(self, amount: int = 1) -> None:
        if not self.enabled or self.closed:
            return
        self.current += amount
        if self.total and self.current >= self.total:
            self.close()
            return
        now = time.monotonic()
        if self.total and now - self.last_render_time < 0.2:
            return
        self.last_render_time = now
        self._render(final=False)

    def close(self) -> None:
        if not self.enabled or self.closed:
            return
        self._render(final=True)
        sys.stderr.write("\n")
        sys.stderr.flush()
        self.closed = True

    def _render(self, final: bool) -> None:
        elapsed = max(0.001, time.monotonic() - self.start_time)
        rate = self.current / elapsed
        width = max(20, min(40, shutil.get_terminal_size((100, 20)).columns - 60))
        if self.total:
            ratio = min(1.0, self.current / self.total)
            filled = int(width * ratio)
            bar = "#" * filled + "-" * (width - filled)
            percent = ratio * 100.0
            remaining = max(0, self.total - self.current)
            eta = remaining / rate if rate > 0 else 0.0
            text = (
                f"\r{self.label} [{bar}] {self.current}/{self.total} "
                f"{percent:5.1f}% {rate:4.1f} frame/s ETA {eta:5.0f}s"
            )
        else:
            spinner = "|" if final else "|/-\\"[self.current % 4]
            text = f"\r{self.label} {spinner} {self.current} frame(s) {rate:4.1f} frame/s"
        sys.stderr.write(text)
        sys.stderr.flush()
