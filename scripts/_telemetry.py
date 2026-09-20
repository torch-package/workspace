"""Best-effort, bounded GPU telemetry for workspace workflows."""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

_QUERY_FIELDS = (
    "timestamp",
    "index",
    "uuid",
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
    "uuid",
    "name",
    "utilization_gpu_percent",
    "utilization_memory_percent",
    "memory_used_mb",
    "memory_total_mb",
    "power_draw_w",
    "power_limit_w",
)
_METRICS = (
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
    uuid: str
    name: str
    utilization_gpu_percent: float | None
    utilization_memory_percent: float | None
    memory_used_mb: float | None
    memory_total_mb: float | None
    power_draw_w: float | None
    power_limit_w: float | None


@dataclass
class _Stats:
    count: int = 0
    minimum: float | None = None
    maximum: float | None = None
    total: float = 0.0

    def add(self, value: float | None) -> None:
        if value is None:
            return
        self.count += 1
        self.total += value
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    def value(self) -> dict[str, float] | None:
        if self.count == 0 or self.minimum is None or self.maximum is None:
            return None
        return {
            "min": self.minimum,
            "max": self.maximum,
            "mean": self.total / self.count,
        }


@dataclass
class _Aggregate:
    samples: int = 0
    devices: dict[str, tuple[str, str]] = field(default_factory=dict)
    metrics: dict[str, _Stats] = field(
        default_factory=lambda: {name: _Stats() for name in _METRICS}
    )

    def add(self, sample: _Sample) -> None:
        self.samples += 1
        self.devices[sample.index] = (sample.uuid, sample.name)
        for name in _METRICS:
            self.metrics[name].add(getattr(sample, name))

    def payload(self) -> dict[str, object]:
        return {
            "gpu_count": len(self.devices),
            "devices": [
                _device_value(index, *self.devices[index])
                for index in sorted(self.devices, key=_device_sort_key)
            ],
            **{name: self.metrics[name].value() for name in _METRICS},
        }


class GpuTelemetry:
    """Context-managed observer that never selects or changes GPU devices."""

    def __init__(
        self,
        *,
        reports_dir: Path,
        name: str,
        sample_interval: float,
        command: str = "nvidia-smi",
        poll_timeout: float = 15.0,
    ) -> None:
        _finite_interval("sample_interval", sample_interval, allow_zero=True)
        _finite_interval("poll_timeout", poll_timeout, allow_zero=False)
        self._reports_dir = reports_dir
        self._name = _safe_name(name)
        self._sample_interval = sample_interval
        self._command = command
        self._poll_timeout = poll_timeout
        self._binary: str | None = None
        self._csv_path: Path | None = None
        self._file: TextIO | None = None
        self._writer: csv.DictWriter[str] | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._aggregate = _Aggregate()
        self._errors: deque[str] = deque(maxlen=5)
        self._visible, self._mask_error = _visible_devices(os.environ.get("CUDA_VISIBLE_DEVICES"))
        self._available = False
        self._reason: str | None = None
        self._started_at: float | None = None
        self._ended_at: float | None = None
        self._state = "new"

    def __enter__(self) -> GpuTelemetry:
        self.start()
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        try:
            self.stop()
        except Exception as error:  # pragma: no cover - final observer safeguard
            self._record_failure(f"GPU telemetry stop failed: {error}")

    def start(self) -> None:
        with self._lock:
            if self._state != "new":
                raise RuntimeError("GPU telemetry cannot be started more than once.")
            self._state = "running"
            self._started_at = time.time()
        if self._sample_interval == 0:
            self._finish_unavailable("disabled")
            return
        if self._mask_error is not None:
            self._record_failure(self._mask_error)
            self._finish_unavailable(self._mask_error)
            return

        try:
            binary = shutil.which(self._command)
        except Exception as error:
            reason = f"GPU telemetry command lookup failed: {error}"
            self._record_failure(reason, unavailable=True)
            self._finish_unavailable(reason)
            return
        if binary is None:
            self._finish_unavailable(f"{self._command} not found")
            return

        self._binary = binary
        if not self._open_csv():
            self._finish_unavailable(self._reason or "GPU telemetry CSV unavailable")
            return

        if not self._poll_once():
            self._finish_unavailable(self._reason or "initial GPU poll failed")
            self._close_file()
            return

        with self._lock:
            self._available = True
        thread = threading.Thread(
            target=self._poll_loop,
            name=f"workspace-{self._name}-gpu-telemetry",
            daemon=True,
        )
        try:
            thread.start()
        except Exception as error:
            reason = f"GPU telemetry thread failed to start: {error}"
            self._record_failure(reason, unavailable=True)
            self._stop.set()
            self._finish_stop()
            return
        self._thread = thread

    def stop(self) -> None:
        with self._lock:
            if self._state in {"new", "stopped"}:
                return
            self._state = "stopping"
        self._stop.set()
        thread = self._thread
        if thread is not None:
            try:
                thread.join(timeout=self._poll_timeout + 1.0)
            except Exception as error:
                self._record_failure(f"GPU telemetry thread join failed: {error}")
            if thread.is_alive():
                message = "GPU telemetry poll did not stop before timeout"
                self._record_failure(message)
                return
        self._finish_stop()

    def summary(self) -> dict[str, object]:
        with self._lock:
            aggregate = _aggregate_copy(self._aggregate)
            errors = list(self._errors)
            available = self._available
            reason = self._reason
            started_at = self._started_at
            ended_at = self._ended_at
            final = self._state == "stopped"
        summary: dict[str, object] = {
            "available": available,
            "reason": reason,
            "final": final,
            "sample_interval_seconds": self._sample_interval,
            "csv_path": None if self._csv_path is None else str(self._csv_path),
            "visible_devices": (
                None if self._visible is None else sorted(self._visible, key=_device_sort_key)
            ),
            "samples": aggregate.samples,
            "started_at": _timestamp(started_at),
            "ended_at": _timestamp(ended_at),
            "duration_seconds": (
                None if started_at is None or ended_at is None else ended_at - started_at
            ),
        }
        if errors:
            summary["errors"] = errors
        if aggregate.samples:
            summary.update(aggregate.payload())
        return summary

    def _poll_loop(self) -> None:
        try:
            while not self._stop.wait(self._sample_interval):
                try:
                    self._poll_once()
                except Exception as error:  # pragma: no cover - observer safeguard
                    self._record_failure(
                        f"GPU telemetry poll failed unexpectedly: {error}",
                        unavailable=True,
                    )
                    self._stop.set()
        finally:
            self._finish_stop()

    def _poll_once(self) -> bool:
        binary = self._binary
        if binary is None:
            self._set_reason(f"{self._command} not found")
            return False
        rows = self._query_rows(binary)
        return False if rows is None else self._record_rows(rows)

    def _query_rows(self, binary: str) -> list[_Sample] | None:
        """Run one bounded ``nvidia-smi`` query and parse visible rows."""

        try:
            completed = subprocess.run(
                [
                    binary,
                    f"--query-gpu={','.join(_QUERY_FIELDS)}",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=self._poll_timeout,
            )
        except Exception as error:
            self._record_failure(str(error))
            return None
        if completed.returncode != 0:
            reason = completed.stderr.strip() or completed.stdout.strip()
            self._record_failure(f"{self._command} failed: {reason}")
            return None

        try:
            rows = _filter_visible_rows(_parse_rows(completed.stdout), self._visible)
        except Exception as error:
            self._record_failure(f"GPU telemetry output parsing failed: {error}")
            return None
        if not rows:
            self._record_failure(f"{self._command} returned no visible GPU rows")
            return None
        return rows

    def _record_rows(self, rows: list[_Sample]) -> bool:
        """Append parsed rows to the CSV and in-memory aggregate."""

        sample_time = time.time()
        stream: TextIO | None = None
        failure: Exception | None = None
        with self._io_lock:
            try:
                if self._writer is None or self._file is None:
                    raise RuntimeError("GPU telemetry CSV writer is unavailable")
                for row in rows:
                    self._writer.writerow(_csv_row(sample_time, row))
                self._file.flush()
            except Exception as error:
                failure = error
                stream = self._file
                self._file = None
                self._writer = None
        if failure is None:
            with self._lock:
                for row in rows:
                    self._aggregate.add(row)
        if failure is not None:
            self._record_failure(
                f"GPU telemetry CSV write failed: {failure}",
                unavailable=True,
            )
            self._stop.set()
            self._close_stream(stream)
            return False
        return True

    def _finish_unavailable(self, reason: str) -> None:
        with self._lock:
            self._available = False
            self._reason = reason
            self._ended_at = self._started_at
            self._state = "stopped"

    def _record_failure(self, message: str, *, unavailable: bool = False) -> None:
        with self._lock:
            self._errors.append(message or "unknown error")
            self._reason = message or "unknown error"
            if unavailable:
                self._available = False

    def _set_reason(self, reason: str) -> None:
        with self._lock:
            self._reason = reason

    def _open_csv(self) -> bool:
        path = self._reports_dir / f"gpu_{self._name}.csv"
        self._csv_path = path
        stream: TextIO | None = None
        try:
            self._reports_dir.mkdir(parents=True, exist_ok=True)
            stream = path.open("w", encoding="utf-8", newline="")
            writer: csv.DictWriter[str] = csv.DictWriter(
                stream,
                fieldnames=_CSV_FIELDS,
            )
            writer.writeheader()
            stream.flush()
        except Exception as error:
            self._record_failure(
                f"GPU telemetry CSV initialization failed: {error}",
                unavailable=True,
            )
            self._close_stream(stream)
            return False
        with self._io_lock:
            self._file = stream
            self._writer = writer
        return True

    def _close_file(self) -> None:
        with self._io_lock:
            stream = self._file
            self._file = None
            self._writer = None
        self._close_stream(stream)

    def _close_stream(self, stream: TextIO | None) -> None:
        if stream is None:
            return
        try:
            stream.flush()
        except Exception as error:
            self._record_failure(
                f"GPU telemetry CSV flush failed: {error}",
                unavailable=True,
            )
        try:
            stream.close()
        except Exception as error:
            self._record_failure(
                f"GPU telemetry CSV close failed: {error}",
                unavailable=True,
            )

    def _finish_stop(self) -> None:
        self._close_file()
        with self._lock:
            if self._ended_at is None:
                self._ended_at = time.time()
            self._state = "stopped"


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
    with monitor:
        yield monitor


def summarize_gpu_csv(
    path: Path,
    *,
    started_at_unix: float | None = None,
    ended_at_unix: float | None = None,
) -> dict[str, object]:
    """Summarize one time window without retaining its samples in memory."""

    if not path.is_file():
        return {
            "available": False,
            "reason": f"GPU telemetry CSV not found: {path}",
            "csv_path": str(path),
            "samples": 0,
        }

    aggregate = _Aggregate()
    first: float | None = None
    last: float | None = None
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sample_time = _float(row.get("sample_time_unix", ""))
            if sample_time is None:
                continue
            if started_at_unix is not None and sample_time < started_at_unix:
                continue
            if ended_at_unix is not None and sample_time > ended_at_unix:
                continue
            first = sample_time if first is None else min(first, sample_time)
            last = sample_time if last is None else max(last, sample_time)
            aggregate.add(_sample_from_csv(row))

    effective_start = started_at_unix if started_at_unix is not None else first
    effective_end = ended_at_unix if ended_at_unix is not None else last
    summary: dict[str, object] = {
        "available": aggregate.samples > 0,
        "reason": (
            None if aggregate.samples else "no GPU telemetry samples in the requested window"
        ),
        "csv_path": str(path),
        "samples": aggregate.samples,
        "started_at": _timestamp(effective_start),
        "ended_at": _timestamp(effective_end),
        "duration_seconds": (
            None
            if effective_start is None or effective_end is None
            else max(0.0, effective_end - effective_start)
        ),
    }
    if aggregate.samples:
        summary.update(aggregate.payload())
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
                uuid=raw[2].strip(),
                name=raw[3].strip(),
                utilization_gpu_percent=_float(raw[4]),
                utilization_memory_percent=_float(raw[5]),
                memory_used_mb=_float(raw[6]),
                memory_total_mb=_float(raw[7]),
                power_draw_w=_float(raw[8]),
                power_limit_w=_float(raw[9]),
            )
        )
    return rows


def _sample_from_csv(row: dict[str, str]) -> _Sample:
    return _Sample(
        timestamp=row.get("timestamp", "").strip(),
        index=row.get("index", "").strip(),
        uuid=row.get("uuid", "").strip(),
        name=row.get("name", "").strip(),
        utilization_gpu_percent=_float(row.get("utilization_gpu_percent", "")),
        utilization_memory_percent=_float(row.get("utilization_memory_percent", "")),
        memory_used_mb=_float(row.get("memory_used_mb", "")),
        memory_total_mb=_float(row.get("memory_total_mb", "")),
        power_draw_w=_float(row.get("power_draw_w", "")),
        power_limit_w=_float(row.get("power_limit_w", "")),
    )


def _csv_row(sample_time: float, sample: _Sample) -> dict[str, object]:
    return {
        "sample_time_unix": sample_time,
        "sample_time_utc": _timestamp(sample_time),
        "timestamp": sample.timestamp,
        "index": sample.index,
        "uuid": sample.uuid,
        "name": sample.name,
        **{name: getattr(sample, name) for name in _METRICS},
    }


def _float(value: str) -> float | None:
    value = value.strip()
    if not value or value.upper() == "N/A":
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _visible_devices(
    value: str | None,
) -> tuple[frozenset[str] | None, str | None]:
    if value is None:
        return None, None
    stripped = value.strip()
    if not stripped or stripped in {"-1", "none", "None"}:
        return frozenset(), None
    identifiers: list[str] = []
    for raw in value.split(","):
        item = raw.strip()
        if item.isdecimal():
            identifiers.append(str(int(item)))
        elif item.startswith(("GPU-", "MIG-")) and len(item) > 4:
            identifiers.append(item)
        else:
            return frozenset(), f"invalid CUDA_VISIBLE_DEVICES entry: {item!r}"
    return frozenset(identifiers), None


def _filter_visible_rows(
    rows: list[_Sample],
    visible: frozenset[str] | None,
) -> list[_Sample]:
    if visible is None:
        return rows
    return [row for row in rows if row.index in visible or row.uuid in visible]


def _aggregate_copy(value: _Aggregate) -> _Aggregate:
    result = _Aggregate(samples=value.samples, devices=dict(value.devices))
    result.metrics = {
        name: _Stats(
            count=stats.count,
            minimum=stats.minimum,
            maximum=stats.maximum,
            total=stats.total,
        )
        for name, stats in value.metrics.items()
    }
    return result


def _device_value(index: str, uuid: str, name: str) -> dict[str, str]:
    value = {"index": index, "name": name}
    if uuid:
        value["uuid"] = uuid
    return value


def _device_sort_key(value: str) -> tuple[int, str]:
    try:
        return int(value), value
    except ValueError:
        return 0, value


def _safe_name(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)
    return safe or "stage"


def _timestamp(value: float | None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(value, UTC).isoformat()


def _finite_interval(name: str, value: float, *, allow_zero: bool) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"GPU telemetry {name} must be numeric.")
    if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
        requirement = "non-negative" if allow_zero else "positive"
        raise ValueError(f"GPU telemetry {name} must be finite and {requirement}.")


__all__ = ["GpuTelemetry", "gpu_monitor", "summarize_gpu_csv"]


@contextmanager
def materialization_heartbeat(
    output_dir: Path,
    *,
    started: float,
    interval: int,
    log: Callable[..., None],
) -> Iterator[None]:
    """Observe a producer's store and stop the observer even if production fails."""
    stop = threading.Event()
    thread = threading.Thread(
        target=_produce_heartbeat,
        args=(stop, started, output_dir, interval, log),
        name="materialization-heartbeat",
        daemon=True,
    )
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1.0)


def log_stage(prefix: str, stage: str, started: float, **fields: object) -> None:
    payload = {"stage": stage, "elapsed_s": round(time.monotonic() - started, 3), **fields}
    print(f"{prefix} {json.dumps(payload, ensure_ascii=False, default=str)}", flush=True)


def _produce_heartbeat(
    stop: threading.Event,
    started: float,
    output_dir: Path,
    interval: int,
    log: Callable[..., None],
) -> None:
    segments_dir = output_dir / "segments"
    while not stop.wait(interval):
        segments = len(list(segments_dir.glob("*"))) if segments_dir.is_dir() else -1
        catalog = output_dir / "catalog.json"
        catalog_mtime = catalog.stat().st_mtime if catalog.is_file() else None
        log(
            "produce_heartbeat",
            started,
            segments=segments,
            catalog_mtime=catalog_mtime,
            **_gpu_snapshot(),
        )

def _gpu_snapshot() -> dict[str, object]:
    try:
        import torch
    except ImportError:
        return {"cuda": "unavailable"}
    if not torch.cuda.is_available():
        return {"cuda": False, "device_count": 0}
    device_count = torch.cuda.device_count()
    current = torch.cuda.current_device() if device_count else None
    return {
        "cuda": True,
        "device_count": device_count,
        "current_device": current,
        "memory_allocated_mb": round(torch.cuda.memory_allocated() / 1_000_000, 1),
        "memory_reserved_mb": round(torch.cuda.memory_reserved() / 1_000_000, 1),
    }
