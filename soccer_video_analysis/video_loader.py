from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator

import cv2

from soccer_video_analysis.utils import LOGGER, SampledFrame, seconds_to_hhmmss


class VideoFrameSampler:
    def __init__(
        self,
        video_path: str | Path,
        sample_interval_seconds: float = 5.0,
        start_timestamp_seconds: float = 0.0,
        end_timestamp_seconds: float | None = None,
    ):
        self.video_path = Path(video_path)
        self.sample_interval_seconds = float(sample_interval_seconds)
        self.start_timestamp_seconds = max(0.0, float(start_timestamp_seconds))
        self.end_timestamp_seconds = None if end_timestamp_seconds is None else max(0.0, float(end_timestamp_seconds))
        if self.sample_interval_seconds <= 0:
            raise ValueError("sample_interval_seconds must be greater than zero")
        if self.end_timestamp_seconds is not None and self.end_timestamp_seconds < self.start_timestamp_seconds:
            raise ValueError("end_timestamp_seconds must be greater than or equal to start_timestamp_seconds")

    def iter_frames(self, max_sampled_frames: int | None = None) -> Iterator[SampledFrame]:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open input video: {self.video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = frame_count / fps if fps else 0.0
        LOGGER.info(
            "Sampling %s from %.2fs to %s at %.2fs intervals (fps=%.3f, frames=%s, duration=%.1fs)",
            self.video_path,
            self.start_timestamp_seconds,
            f"{self.end_timestamp_seconds:.2f}s" if self.end_timestamp_seconds is not None else "end",
            self.sample_interval_seconds,
            fps,
            frame_count,
            duration,
        )

        sampled = 0
        timestamp = self.start_timestamp_seconds
        stop_timestamp = self._stop_timestamp(duration, frame_count)
        while timestamp <= stop_timestamp or frame_count == 0:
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
        if self.start_timestamp_seconds > duration:
            total = 0
        else:
            stop_timestamp = self._stop_timestamp(duration, frame_count)
            total = math.floor((stop_timestamp - self.start_timestamp_seconds) / self.sample_interval_seconds) + 1
        if max_sampled_frames is not None:
            total = min(total, max_sampled_frames)
        return max(0, total)

    def _stop_timestamp(self, duration: float, frame_count: int) -> float:
        if frame_count == 0:
            return self.end_timestamp_seconds if self.end_timestamp_seconds is not None else float("inf")
        if self.end_timestamp_seconds is None:
            return duration
        return min(duration, self.end_timestamp_seconds)
