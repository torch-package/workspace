"""Runtime telemetry helpers for WMT19 TTS filter workflows.

The helpers collect best-effort GPU samples next to filter reports. Missing
nvidia-smi is recorded in the returned summary instead of failing the filter,
so the reports stay usable on CPU-only development machines.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

_QUERY_FIELDS = (
    "timestamp",
    "index",
    "name",
    "utilization.gpu",
    "utilization.memory",
    "memory.used",
    "memory.total",
    "power.draw",
    "power.limit",
)
_CSV_FIELDS = (
    "sample_time_unix",
    "sample_time_utc",
    "timestamp",
    "index",
    "name",
    "utilization_gpu_percent",
    "utilization_memory_percent",
    "memory_used_mb",
    "memory_total_mb",
    "power_draw_w",
    "power_limit_w",
)


@dataclass(frozen=True)
class _Sample:
    timestamp: str
    index: str
    name: str
    utilization_gpu_percent: float | None
    utilization_memory_percent: float | None
    memory_used_mb: float | None
    memory_total_mb: float | None
    power_draw_w: float | None
    power_limit_w: float | None


class GpuTelemetry:
    """Collect GPU utilization samples for one filter stage."""

    def __init__(
        self,
        *,
        reports_dir: Path,
        name: str,
        sample_interval: float,
        command: str = "nvidia-smi",
    ) -> None:
        self._reports_dir = reports_dir
        self._name = _safe_name(name)
        self._sample_interval = sample_interval
        self._command = command
        self._binary: str | None = None
        self._csv_path: Path | None = None
        self._file: TextIO | None = None
        self._writer: csv.DictWriter[str] | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._samples: list[_Sample] = []
        self._errors: list[str] = []
        self._visible_indices = _visible_gpu_indices(
            os.environ.get("CUDA_VISIBLE_DEVICES"),
        )
        self._available = False
        self._reason: str | None = None
        self._started_at: float | None = None
        self._ended_at: float | None = None

    def start(self) -> None:
        self._started_at = time.time()
        if self._sample_interval <= 0:
            self._reason = "disabled"
            self._ended_at = self._started_at
            return

        binary = shutil.which(self._command)
        if binary is None:
            self._reason = f"{self._command} not found"
            self._ended_at = self._started_at
            return

        self._binary = binary
        self._reports_dir.mkdir(parents=True, exist_ok=True)
        self._csv_path = self._reports_dir / f"gpu_{self._name}.csv"
        self._file = self._csv_path.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=_CSV_FIELDS)
        self._writer.writeheader()
        self._file.flush()

        if not self._poll_once():
            self._ended_at = time.time()
            self._close_file()
            return

        self._available = True
        self._thread = threading.Thread(
            target=self._poll_loop,
            name=f"wmt19-{self._name}-gpu-telemetry",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, min(self._sample_interval, 5.0)))
        self._ended_at = time.time()
        self._close_file()

    def summary(self) -> dict[str, object]:
        with self._lock:
            samples = list(self._samples)
            errors = list(self._errors)
        summary: dict[str, object] = {
            "available": self._available,
            "reason": self._reason,
            "sample_interval_seconds": self._sample_interval,
            "csv_path": None if self._csv_path is None else str(self._csv_path),
            "visible_devices": None
            if self._visible_indices is None
            else sorted(self._visible_indices, key=_device_sort_key),
            "samples": len(samples),
            "started_at": _timestamp(self._started_at),
            "ended_at": _timestamp(self._ended_at),
            "duration_seconds": None
            if self._started_at is None or self._ended_at is None
            else self._ended_at - self._started_at,
        }
        if errors:
            summary["errors"] = errors[:5]
        if not samples:
            return summary

        summary["gpu_count"] = len({sample.index for sample in samples})
        summary.update(_sample_stats(samples))
        return summary

    def _poll_loop(self) -> None:
        while not self._stop.wait(self._sample_interval):
            self._poll_once()

    def _poll_once(self) -> bool:
        if self._binary is None:
            self._reason = f"{self._command} not found"
            return False
        try:
            completed = subprocess.run(
                [
                    self._binary,
                    f"--query-gpu={','.join(_QUERY_FIELDS)}",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            self._record_error(str(error))
            self._reason = str(error)
            return False

        if completed.returncode != 0:
            reason = completed.stderr.strip() or completed.stdout.strip()
            self._record_error(reason)
            self._reason = f"{self._command} failed: {reason}"
            return False

        rows = _filter_visible_rows(_parse_rows(completed.stdout), self._visible_indices)
        if not rows:
            self._reason = f"{self._command} returned no GPU rows"
            self._record_error(self._reason)
            return False

        sample_time = time.time()
        with self._lock:
            for row in rows:
                self._samples.append(row)
                if self._writer is not None:
                    self._writer.writerow(_csv_row(sample_time, row))
            if self._file is not None:
                self._file.flush()
        return True

    def _record_error(self, message: str) -> None:
        if not message:
            message = "unknown error"
        with self._lock:
            self._errors.append(message)

    def _close_file(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None


@contextmanager
def gpu_monitor(
    reports_dir: Path,
    name: str,
    sample_interval: float,
) -> Iterator[GpuTelemetry]:
    monitor = GpuTelemetry(
        reports_dir=reports_dir,
        name=name,
        sample_interval=sample_interval,
    )
    monitor.start()
    try:
        yield monitor
    finally:
        monitor.stop()


def summarize_gpu_csv(
    path: Path,
    *,
    started_at_unix: float | None = None,
    ended_at_unix: float | None = None,
) -> dict[str, object]:
    """Summarize a time window from a GPU telemetry CSV report."""
    if not path.is_file():
        return {
            "available": False,
            "reason": f"GPU telemetry CSV not found: {path}",
            "csv_path": str(path),
            "samples": 0,
        }

    samples: list[_Sample] = []
    observed_times: list[float] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sample_time = _float(row.get("sample_time_unix", ""))
            if sample_time is None:
                continue
            if started_at_unix is not None and sample_time < started_at_unix:
                continue
            if ended_at_unix is not None and sample_time > ended_at_unix:
                continue
            observed_times.append(sample_time)
            samples.append(
                _Sample(
                    timestamp=row.get("timestamp", "").strip(),
                    index=row.get("index", "").strip(),
                    name=row.get("name", "").strip(),
                    utilization_gpu_percent=_float(
                        row.get("utilization_gpu_percent", ""),
                    ),
                    utilization_memory_percent=_float(
                        row.get("utilization_memory_percent", ""),
                    ),
                    memory_used_mb=_float(row.get("memory_used_mb", "")),
                    memory_total_mb=_float(row.get("memory_total_mb", "")),
                    power_draw_w=_float(row.get("power_draw_w", "")),
                    power_limit_w=_float(row.get("power_limit_w", "")),
                )
            )

    effective_start = started_at_unix
    if effective_start is None and observed_times:
        effective_start = min(observed_times)
    effective_end = ended_at_unix
    if effective_end is None and observed_times:
        effective_end = max(observed_times)
    summary: dict[str, object] = {
        "available": bool(samples),
        "reason": None if samples else "no GPU telemetry samples in the requested window",
        "csv_path": str(path),
        "samples": len(samples),
        "started_at": _timestamp(effective_start),
        "ended_at": _timestamp(effective_end),
        "duration_seconds": None
        if effective_start is None or effective_end is None
        else max(0.0, effective_end - effective_start),
    }
    if samples:
        summary["gpu_count"] = len({sample.index for sample in samples})
        summary.update(_sample_stats(samples))
    return summary


def _parse_rows(output: str) -> list[_Sample]:
    rows: list[_Sample] = []
    for raw in csv.reader(output.splitlines()):
        if len(raw) != len(_QUERY_FIELDS):
            continue
        rows.append(
            _Sample(
                timestamp=raw[0].strip(),
                index=raw[1].strip(),
                name=raw[2].strip(),
                utilization_gpu_percent=_float(raw[3]),
                utilization_memory_percent=_float(raw[4]),
                memory_used_mb=_float(raw[5]),
                memory_total_mb=_float(raw[6]),
                power_draw_w=_float(raw[7]),
                power_limit_w=_float(raw[8]),
            )
        )
    return rows


def _csv_row(sample_time: float, sample: _Sample) -> dict[str, object]:
    return {
        "sample_time_unix": sample_time,
        "sample_time_utc": _timestamp(sample_time),
        "timestamp": sample.timestamp,
        "index": sample.index,
        "name": sample.name,
        "utilization_gpu_percent": sample.utilization_gpu_percent,
        "utilization_memory_percent": sample.utilization_memory_percent,
        "memory_used_mb": sample.memory_used_mb,
        "memory_total_mb": sample.memory_total_mb,
        "power_draw_w": sample.power_draw_w,
        "power_limit_w": sample.power_limit_w,
    }


def _float(value: str) -> float | None:
    value = value.strip()
    if not value or value.upper() == "N/A":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _stats(values: Iterator[float | None]) -> dict[str, float] | None:
    observed = [value for value in values if value is not None]
    if not observed:
        return None
    return {
        "min": min(observed),
        "max": max(observed),
        "mean": sum(observed) / len(observed),
    }


def _sample_stats(samples: list[_Sample]) -> dict[str, object]:
    return {
        "devices": _devices(samples),
        "utilization_gpu_percent": _stats(sample.utilization_gpu_percent for sample in samples),
        "utilization_memory_percent": _stats(
            sample.utilization_memory_percent for sample in samples
        ),
        "memory_used_mb": _stats(sample.memory_used_mb for sample in samples),
        "memory_total_mb": _stats(sample.memory_total_mb for sample in samples),
        "power_draw_w": _stats(sample.power_draw_w for sample in samples),
        "power_limit_w": _stats(sample.power_limit_w for sample in samples),
    }


def _devices(samples: list[_Sample]) -> list[dict[str, str]]:
    devices: dict[str, str] = {}
    for sample in samples:
        devices[sample.index] = sample.name
    return [
        {"index": index, "name": devices[index]} for index in sorted(devices, key=_device_sort_key)
    ]


def _device_sort_key(value: str) -> tuple[int, str]:
    try:
        return int(value), value
    except ValueError:
        return 0, value


def _visible_gpu_indices(value: str | None) -> frozenset[str] | None:
    if value is None or not value.strip():
        return None
    if value.strip() in {"-1", "none", "None"}:
        return frozenset()
    indexes = []
    for item in value.split(","):
        item = item.strip()
        if item.isdecimal():
            indexes.append(str(int(item)))
    if not indexes:
        return None
    return frozenset(indexes)


def _filter_visible_rows(
    rows: list[_Sample],
    visible_indices: frozenset[str] | None,
) -> list[_Sample]:
    if visible_indices is None:
        return rows
    return [row for row in rows if row.index in visible_indices]


def _safe_name(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)
    return safe or "stage"


def _timestamp(value: float | None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


__all__ = ["GpuTelemetry", "gpu_monitor", "summarize_gpu_csv"]
