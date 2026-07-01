from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator

import cv2

from soccer_video_analysis.utils import LOGGER, SampledFrame, seconds_to_hhmmss


class VideoFrameSampler:
    def __init__(self, video_path: str | Path, sample_interval_seconds: float = 5.0):
        self.video_path = Path(video_path)
        self.sample_interval_seconds = float(sample_interval_seconds)
        if self.sample_interval_seconds <= 0:
            raise ValueError("sample_interval_seconds must be greater than zero")

    def iter_frames(self, max_sampled_frames: int | None = None) -> Iterator[SampledFrame]:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open input video: {self.video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = frame_count / fps if fps else 0.0
        LOGGER.info(
            "Sampling %s at %.2fs intervals (fps=%.3f, frames=%s, duration=%.1fs)",
            self.video_path,
            self.sample_interval_seconds,
            fps,
            frame_count,
            duration,
        )

        sampled = 0
        timestamp = 0.0
        while timestamp <= duration or frame_count == 0:
            frame_index = int(round(timestamp * fps))
            if frame_count and frame_index >= frame_count:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok:
                break

            yield SampledFrame(
                image=frame,
                frame_index=frame_index,
                timestamp_seconds=timestamp,
                timestamp_hhmmss=seconds_to_hhmmss(timestamp),
            )

            sampled += 1
            if max_sampled_frames is not None and sampled >= max_sampled_frames:
                break
            timestamp += self.sample_interval_seconds

        cap.release()
        LOGGER.info("Sampled %s frame(s)", sampled)

    def estimated_sample_count(self, max_sampled_frames: int | None = None) -> int | None:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            return max_sampled_frames

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if frame_count <= 0 or fps <= 0:
            return max_sampled_frames

        duration = frame_count / fps
        total = math.floor(duration / self.sample_interval_seconds) + 1
        if max_sampled_frames is not None:
            total = min(total, max_sampled_frames)
        return max(0, total)
