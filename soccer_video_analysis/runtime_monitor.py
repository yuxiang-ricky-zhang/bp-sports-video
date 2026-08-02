from __future__ import annotations

import csv
import json
import os
import platform
import pickle
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from soccer_video_analysis.utils import LOGGER, ensure_dir


@dataclass
class RuntimeState:
    stats: dict = field(default_factory=dict)
    touch_events: list = field(default_factory=list)
    sampled_rows: list[dict] = field(default_factory=list)
    field_positions: list = field(default_factory=list)
    processing_records: list[dict] = field(default_factory=list)
    token_usage_records: list[dict] = field(default_factory=list)
    last_counted_events: dict = field(default_factory=dict)
    event_number: int = 1
    completed_frame_indices: set[int] = field(default_factory=set)
    last_completed_frame_index: int | None = None
    last_completed_timestamp_seconds: float | None = None
    last_completed_timestamp_hhmmss: str | None = None


class RuntimeCheckpoint:
    def __init__(self, output_dir: str | Path, enabled: bool = True):
        self.output_dir = ensure_dir(output_dir)
        self.enabled = enabled
        self.state_path = self.output_dir / "runtime_checkpoint.pkl"
        self.progress_path = self.output_dir / "runtime_checkpoint.json"

    def load(self) -> RuntimeState:
        if not self.enabled or not self.state_path.exists():
            return RuntimeState()
        try:
            with self.state_path.open("rb") as handle:
                state = pickle.load(handle)
            if isinstance(state, RuntimeState):
                self._ensure_state_defaults(state)
                LOGGER.info(
                    "Resuming from checkpoint at frame=%s timestamp=%s",
                    state.last_completed_frame_index,
                    state.last_completed_timestamp_hhmmss,
                )
                return state
        except Exception as exc:
            LOGGER.warning("Could not load checkpoint %s: %s", self.state_path, exc)
        return RuntimeState()

    @staticmethod
    def _ensure_state_defaults(state: RuntimeState) -> None:
        for name, default in (
            ("processing_records", []),
            ("token_usage_records", []),
            ("field_positions", []),
            ("completed_frame_indices", set()),
        ):
            if not hasattr(state, name):
                setattr(state, name, default.copy() if hasattr(default, "copy") else default)

    def save(self, state: RuntimeState) -> None:
        if not self.enabled:
            return
        tmp_state = self.state_path.with_suffix(".tmp")
        with tmp_state.open("wb") as handle:
            pickle.dump(state, handle)
        os.replace(tmp_state, self.state_path)

        progress = {
            "last_completed_frame_index": state.last_completed_frame_index,
            "last_completed_timestamp_seconds": state.last_completed_timestamp_seconds,
            "last_completed_timestamp_hhmmss": state.last_completed_timestamp_hhmmss,
            "num_completed_sampled_frames": len(state.completed_frame_indices),
            "num_touch_events": len(state.touch_events),
            "num_processing_time_records": len(state.processing_records),
            "num_token_usage_records": len(state.token_usage_records),
            "next_event_number": state.event_number,
        }
        tmp_progress = self.progress_path.with_suffix(".tmp")
        with tmp_progress.open("w", encoding="utf-8") as handle:
            json.dump(progress, handle, indent=2)
        os.replace(tmp_progress, self.progress_path)

    def clear(self) -> None:
        for path in (self.state_path, self.progress_path):
            if path.exists():
                path.unlink()


class ResourceMonitor:
    def __init__(
        self,
        output_dir: str | Path,
        sample_interval_seconds: float = 5.0,
        enabled: bool = True,
        monitor_gpu: bool = False,
    ):
        self.output_dir = ensure_dir(output_dir)
        self.sample_interval_seconds = max(0.5, float(sample_interval_seconds))
        self.enabled = enabled
        self.monitor_gpu = monitor_gpu
        self.samples: list[dict[str, Any]] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._process = None

    def start(self) -> None:
        if not self.enabled:
            return
        try:
            import psutil

            self._process = psutil.Process(os.getpid())
            self._process.cpu_percent(interval=None)
            psutil.cpu_percent(interval=None)
        except Exception as exc:
            LOGGER.warning("psutil is unavailable; resource monitoring disabled: %s", exc)
            self.enabled = False
            return

        self._thread = threading.Thread(target=self._run, name="resource-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self.enabled:
            return
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self.sample_interval_seconds + 1.0)
        self._collect_sample()

    def write_reports(self) -> dict[str, Path]:
        if not self.enabled:
            return {}
        samples_path = self.output_dir / "resource_usage_samples.csv"
        summary_path = self.output_dir / "resource_usage_summary.json"
        self._write_samples(samples_path)
        summary = self.summary()
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        return {"resource_samples": samples_path, "resource_summary": summary_path}

    def summary(self) -> dict[str, Any]:
        return self._summary()

    def _run(self) -> None:
        while not self._stop_event.wait(self.sample_interval_seconds):
            self._collect_sample()

    def _collect_sample(self) -> None:
        if self._process is None:
            return
        try:
            import psutil

            mem = self._process.memory_info()
            vm = psutil.virtual_memory()
            sample: dict[str, Any] = {
                "timestamp_seconds": time.time(),
                "process_cpu_percent": self._process.cpu_percent(interval=None),
                "system_cpu_percent": psutil.cpu_percent(interval=None),
                "process_rss_mb": mem.rss / (1024 * 1024),
                "system_memory_used_mb": vm.used / (1024 * 1024),
                "system_memory_total_mb": vm.total / (1024 * 1024),
                "system_memory_percent": vm.percent,
            }
            if self.monitor_gpu:
                sample.update(self._gpu_sample())
            self.samples.append(sample)
        except Exception as exc:
            LOGGER.debug("Resource sample failed: %s", exc)

    @staticmethod
    def _gpu_sample() -> dict[str, Any]:
        query = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
            "--format=csv,noheader,nounits",
        ]
        try:
            result = subprocess.run(query, check=True, capture_output=True, text=True, timeout=2)
        except Exception:
            return {}
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if not lines:
            return {}

        gpu_utils: list[float] = []
        gpu_mems_used: list[float] = []
        gpu_mems_total: list[float] = []
        gpu_powers: list[float] = []
        for line in lines:
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 4:
                continue
            try:
                gpu_utils.append(float(parts[0]))
                gpu_mems_used.append(float(parts[1]))
                gpu_mems_total.append(float(parts[2]))
                gpu_powers.append(float(parts[3]))
            except ValueError:
                continue
        if not gpu_utils:
            return {}
        return {
            "gpu_count": len(gpu_utils),
            "gpu_util_percent_avg": sum(gpu_utils) / len(gpu_utils),
            "gpu_util_percent_peak": max(gpu_utils),
            "gpu_memory_used_mb_total": sum(gpu_mems_used),
            "gpu_memory_total_mb_total": sum(gpu_mems_total),
            "gpu_power_watts_total": sum(gpu_powers),
        }

    def _write_samples(self, path: Path) -> None:
        columns = sorted({key for sample in self.samples for key in sample})
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for sample in self.samples:
                writer.writerow(sample)

    def _summary(self) -> dict[str, Any]:
        if not self.samples:
            return {"num_samples": 0, "environment": self._environment_summary()}
        numeric_keys = sorted(
            {
                key
                for sample in self.samples
                for key, value in sample.items()
                if key != "timestamp_seconds" and isinstance(value, (int, float))
            }
        )
        summary: dict[str, Any] = {
            "num_samples": len(self.samples),
            "sample_interval_seconds": self.sample_interval_seconds,
            "duration_seconds": max(sample["timestamp_seconds"] for sample in self.samples)
            - min(sample["timestamp_seconds"] for sample in self.samples),
            "environment": self._environment_summary(),
        }
        for key in numeric_keys:
            values = [float(sample[key]) for sample in self.samples if key in sample]
            if not values:
                continue
            summary[f"avg_{key}"] = sum(values) / len(values)
            summary[f"peak_{key}"] = max(values)
        return summary

    @staticmethod
    def _environment_summary() -> dict[str, Any]:
        summary: dict[str, Any] = {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count_logical": os.cpu_count(),
        }
        try:
            import psutil

            vm = psutil.virtual_memory()
            summary["system_memory_total_mb"] = vm.total / (1024 * 1024)
            summary["cpu_count_physical"] = psutil.cpu_count(logical=False)
        except Exception:
            pass
        gpu_inventory = ResourceMonitor._gpu_inventory()
        if gpu_inventory:
            summary["gpus"] = gpu_inventory
        return summary

    @staticmethod
    def _gpu_inventory() -> list[dict[str, Any]]:
        query = [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
        try:
            result = subprocess.run(query, check=True, capture_output=True, text=True, timeout=2)
        except Exception:
            return []

        inventory: list[dict[str, Any]] = []
        for line in result.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                memory_total_mb = float(parts[1])
            except ValueError:
                memory_total_mb = None
            inventory.append(
                {
                    "name": parts[0],
                    "memory_total_mb": memory_total_mb,
                    "driver_version": parts[2],
                }
            )
        return inventory


class ProcessingTimer:
    def __init__(self, output_dir: str | Path, records: list[dict] | None = None):
        self.output_dir = ensure_dir(output_dir)
        self.records: list[dict[str, Any]] = records if records is not None else []

    def add_frame(
        self,
        *,
        frame_index: int,
        timestamp_seconds: float,
        timestamp_hhmmss: str,
        total_seconds: float,
        detection_seconds: float,
        vlm_seconds: float,
        touch_seconds: float,
        num_players_detected: int,
        num_balls_detected: int,
        num_touch_candidates: int,
        num_touch_events_added: int,
    ) -> None:
        self.records.append(
            {
                "frame_index": frame_index,
                "timestamp_seconds": timestamp_seconds,
                "timestamp_hhmmss": timestamp_hhmmss,
                "total_seconds": total_seconds,
                "detection_seconds": detection_seconds,
                "vlm_seconds": vlm_seconds,
                "touch_seconds": touch_seconds,
                "num_players_detected": num_players_detected,
                "num_balls_detected": num_balls_detected,
                "num_touch_candidates": num_touch_candidates,
                "num_touch_events_added": num_touch_events_added,
            }
        )

    def write_reports(
        self,
        resource_summary: dict[str, Any] | None = None,
        run_wall_clock_seconds: float | None = None,
    ) -> dict[str, Path]:
        samples_path = self.output_dir / "processing_time_samples.csv"
        summary_path = self.output_dir / "processing_time_summary.json"
        self._write_samples(samples_path)
        summary = self.summary(resource_summary=resource_summary, run_wall_clock_seconds=run_wall_clock_seconds)
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        return {"processing_time_samples": samples_path, "processing_time_summary": summary_path}

    def summary(
        self,
        resource_summary: dict[str, Any] | None = None,
        run_wall_clock_seconds: float | None = None,
    ) -> dict[str, Any]:
        if not self.records:
            summary: dict[str, Any] = {
                "num_processed_frames": 0,
                "total_processing_seconds": 0.0,
                "total_run_wall_clock_seconds": run_wall_clock_seconds,
                "vm_sizing_estimate": self._vm_sizing_estimate(resource_summary or {}, None),
            }
            return summary

        total_processing_seconds = sum(float(item["total_seconds"]) for item in self.records)
        avg_processing_seconds = total_processing_seconds / len(self.records)
        summary = {
            "num_processed_frames": len(self.records),
            "total_processing_seconds": total_processing_seconds,
            "total_run_wall_clock_seconds": run_wall_clock_seconds,
            "avg_processing_seconds_per_frame": avg_processing_seconds,
            "peak_processing_seconds_per_frame": max(float(item["total_seconds"]) for item in self.records),
            "avg_detection_seconds_per_frame": self._avg("detection_seconds"),
            "peak_detection_seconds_per_frame": self._peak("detection_seconds"),
            "avg_vlm_seconds_per_frame": self._avg("vlm_seconds"),
            "peak_vlm_seconds_per_frame": self._peak("vlm_seconds"),
            "avg_touch_seconds_per_frame": self._avg("touch_seconds"),
            "peak_touch_seconds_per_frame": self._peak("touch_seconds"),
            "sampled_frames_per_second": len(self.records) / max(total_processing_seconds, 1e-9),
            "seconds_per_video_minute_at_current_sample_interval": avg_processing_seconds * (60.0 / self._sample_interval_guess()),
        }
        summary["vm_sizing_estimate"] = self._vm_sizing_estimate(resource_summary or {}, summary)
        return summary

    def _write_samples(self, path: Path) -> None:
        columns = [
            "frame_index",
            "timestamp_seconds",
            "timestamp_hhmmss",
            "total_seconds",
            "detection_seconds",
            "vlm_seconds",
            "touch_seconds",
            "num_players_detected",
            "num_balls_detected",
            "num_touch_candidates",
            "num_touch_events_added",
        ]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for record in self.records:
                writer.writerow(record)

    def _avg(self, key: str) -> float:
        return sum(float(item[key]) for item in self.records) / len(self.records)

    def _peak(self, key: str) -> float:
        return max(float(item[key]) for item in self.records)

    def _sample_interval_guess(self) -> float:
        if len(self.records) < 2:
            return 3.0
        timestamps = sorted(float(item["timestamp_seconds"]) for item in self.records)
        gaps = [b - a for a, b in zip(timestamps, timestamps[1:]) if b > a]
        if not gaps:
            return 3.0
        return sum(gaps) / len(gaps)

    @staticmethod
    def _vm_sizing_estimate(
        resource_summary: dict[str, Any],
        timing_summary: dict[str, Any] | None,
    ) -> dict[str, Any]:
        avg_process_cpu = float(resource_summary.get("avg_process_cpu_percent", 0.0) or 0.0)
        peak_process_cpu = float(resource_summary.get("peak_process_cpu_percent", 0.0) or 0.0)
        peak_process_rss_mb = float(resource_summary.get("peak_process_rss_mb", 0.0) or 0.0)
        peak_system_memory_percent = float(resource_summary.get("peak_system_memory_percent", 0.0) or 0.0)

        cpu_basis = max(avg_process_cpu, peak_process_cpu * 0.6, 100.0)
        recommended_vcpus = max(2, min(64, int((cpu_basis / 100.0) + 1.999)))
        memory_basis_mb = max(peak_process_rss_mb * 1.5, 4096.0)
        recommended_memory_gb = max(4, int((memory_basis_mb / 1024.0) + 1.999))

        estimate = {
            "recommended_vcpus": recommended_vcpus,
            "recommended_memory_gb": recommended_memory_gb,
            "gpu_required": False,
            "basis": {
                "avg_process_cpu_percent": avg_process_cpu,
                "peak_process_cpu_percent": peak_process_cpu,
                "peak_process_rss_mb": peak_process_rss_mb,
                "peak_system_memory_percent": peak_system_memory_percent,
            },
            "notes": [
                "Designed for CPU object detection plus cloud VLM; no cloud GPU is required for the default mode.",
                "vCPU estimate treats 100% process CPU as one fully used CPU core and adds headroom.",
                "Memory estimate uses peak Python RSS with 50% headroom and a 4 GB minimum.",
                "Run a longer representative segment for a more stable estimate before choosing a production VM.",
            ],
        }
        if timing_summary:
            estimate["basis"]["avg_processing_seconds_per_frame"] = timing_summary.get(
                "avg_processing_seconds_per_frame",
                0.0,
            )
            estimate["basis"]["sampled_frames_per_second"] = timing_summary.get("sampled_frames_per_second", 0.0)
        return estimate
