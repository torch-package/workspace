from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from typing import Any, cast

import pytest

from scripts import _telemetry as telemetry_module
from scripts._telemetry import GpuTelemetry, summarize_gpu_csv


class _TestStream:
    def __init__(
        self,
        *,
        flush_error: Exception | None = None,
        close_error: Exception | None = None,
    ) -> None:
        self.flush_error = flush_error
        self.close_error = close_error
        self.closed = False

    def fileno(self) -> int:
        raise OSError("test stream has no file descriptor")

    def flush(self) -> None:
        if self.flush_error is not None:
            raise self.flush_error

    def close(self) -> None:
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


def test_gpu_telemetry_disabled_records_reason(tmp_path: Path) -> None:
    monitor = GpuTelemetry(
        reports_dir=tmp_path,
        name="speech",
        sample_interval=0.0,
    )

    monitor.start()
    monitor.stop()
    summary = monitor.summary()

    assert summary["available"] is False
    assert summary["reason"] == "disabled"
    assert summary["csv_path"] is None
    assert summary["samples"] == 0


@pytest.mark.parametrize("value", (float("nan"), float("inf"), float("-inf"), -0.1))
def test_gpu_telemetry_rejects_invalid_sample_interval(
    tmp_path: Path,
    value: float,
) -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        GpuTelemetry(reports_dir=tmp_path, name="invalid", sample_interval=value)


def test_gpu_telemetry_collects_csv_and_utilization_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    fake_nvidia_smi = tmp_path / "nvidia-smi"
    fake_nvidia_smi.write_text(
        "#!/bin/sh\n"
        "printf '%s\n' "
        "'2026/08/02 12:00:00.000, 0, GPU-fake, Fake GPU, 75, 32, 12000, 40960, 180.5, 250.0'\n",
        encoding="utf-8",
    )
    fake_nvidia_smi.chmod(0o755)
    reports_dir = tmp_path / "reports"
    monitor = GpuTelemetry(
        reports_dir=reports_dir,
        name="translation",
        sample_interval=60.0,
        command=str(fake_nvidia_smi),
    )

    monitor.start()
    monitor.stop()
    summary = monitor.summary()

    assert summary["available"] is True
    assert summary["reason"] is None
    assert summary["samples"] == 1
    assert summary["gpu_count"] == 1
    assert summary["devices"] == [
        {"index": "0", "name": "Fake GPU", "uuid": "GPU-fake"}
    ]
    utilization = cast(dict[str, Any], summary["utilization_gpu_percent"])
    memory_used = cast(dict[str, Any], summary["memory_used_mb"])
    power_draw = cast(dict[str, Any], summary["power_draw_w"])
    assert utilization["mean"] == 75.0
    assert memory_used["max"] == 12000.0
    assert power_draw["mean"] == 180.5
    csv_path = Path(cast(str, summary["csv_path"]))
    assert csv_path == reports_dir / "gpu_translation.csv"
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "utilization_gpu_percent" in csv_text
    assert "Fake GPU" in csv_text


def test_gpu_telemetry_filters_cuda_visible_devices(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    fake_nvidia_smi = tmp_path / "nvidia-smi"
    fake_nvidia_smi.write_text(
        "#!/bin/sh\n"
        "printf '%s\n' "
        "'2026/08/02 12:00:00.000, 0, GPU-idle, Idle GPU, 0, 1, 10, 40960, 10.0, 250.0' "
        "'2026/08/02 12:00:00.000, 2, GPU-busy, Busy GPU, 80, 40, 20000, 40960, 200.0, 250.0'\n",
        encoding="utf-8",
    )
    fake_nvidia_smi.chmod(0o755)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monitor = GpuTelemetry(
        reports_dir=tmp_path / "reports",
        name="tts",
        sample_interval=60.0,
        command=str(fake_nvidia_smi),
    )

    monitor.start()
    monitor.stop()
    summary = monitor.summary()

    assert summary["samples"] == 1
    assert summary["visible_devices"] == ["2"]
    assert summary["devices"] == [
        {"index": "2", "name": "Busy GPU", "uuid": "GPU-busy"}
    ]
    utilization = cast(dict[str, Any], summary["utilization_gpu_percent"])
    assert utilization["mean"] == 80.0


@pytest.mark.parametrize("visible", ("GPU-busy", "MIG-busy"))
def test_gpu_telemetry_filters_uuid_visible_devices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    visible: str,
) -> None:
    fake_nvidia_smi = tmp_path / "nvidia-smi"
    fake_nvidia_smi.write_text(
        "#!/bin/sh\n"
        "printf '%s\n' "
        "'2026/08/02 12:00:00.000, 0, GPU-idle, Idle GPU, 0, 1, 10, 40960, 10.0, 250.0' "
        f"'2026/08/02 12:00:00.000, 1, {visible}, Busy GPU, 80, 40, 20000, 40960, 200.0, 250.0'\n",
        encoding="utf-8",
    )
    fake_nvidia_smi.chmod(0o755)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monitor = GpuTelemetry(
        reports_dir=tmp_path / "reports",
        name="uuid",
        sample_interval=60.0,
        command=str(fake_nvidia_smi),
    )

    monitor.start()
    monitor.stop()

    summary = monitor.summary()
    assert summary["samples"] == 1
    assert summary["visible_devices"] == [visible]
    assert summary["devices"] == [
        {"index": "1", "name": "Busy GPU", "uuid": visible}
    ]


def test_gpu_telemetry_empty_mask_observes_no_devices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_nvidia_smi = tmp_path / "nvidia-smi"
    fake_nvidia_smi.write_text(
        "#!/bin/sh\n"
        "printf '%s\n' "
        "'2026/08/02 12:00:00.000, 0, GPU-idle, Idle GPU, 0, 1, 10, 40960, 10.0, 250.0'\n",
        encoding="utf-8",
    )
    fake_nvidia_smi.chmod(0o755)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monitor = GpuTelemetry(
        reports_dir=tmp_path / "reports",
        name="empty",
        sample_interval=60.0,
        command=str(fake_nvidia_smi),
    )

    monitor.start()
    summary = monitor.summary()

    assert summary["available"] is False
    assert summary["visible_devices"] == []
    assert summary["samples"] == 0
    assert "no visible GPU rows" in cast(str, summary["reason"])


def test_gpu_telemetry_records_poll_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("scripts._telemetry.shutil.which", lambda _command: "/gpu")

    def timeout(*_args: Any, **_kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired("nvidia-smi", 0.01)

    monkeypatch.setattr("scripts._telemetry.subprocess.run", timeout)
    monitor = GpuTelemetry(
        reports_dir=tmp_path,
        name="timeout",
        sample_interval=1.0,
        poll_timeout=0.01,
    )

    monitor.start()
    monitor.stop()
    summary = monitor.summary()

    assert summary["available"] is False
    assert summary["samples"] == 0
    assert summary["errors"]


def test_gpu_telemetry_rejects_reentrant_start(tmp_path: Path) -> None:
    monitor = GpuTelemetry(
        reports_dir=tmp_path,
        name="disabled",
        sample_interval=0.0,
    )
    monitor.start()

    with pytest.raises(RuntimeError, match="more than once"):
        monitor.start()


def test_gpu_telemetry_csv_initialization_failure_is_best_effort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports_dir = tmp_path / "reports"
    reports_dir.write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(telemetry_module.shutil, "which", lambda _command: "/gpu")
    monitor = GpuTelemetry(
        reports_dir=reports_dir,
        name="open-failure",
        sample_interval=1.0,
    )

    monitor.start()

    summary = monitor.summary()
    assert summary["available"] is False
    assert summary["final"] is True
    assert "CSV initialization failed" in cast(str, summary["reason"])
    assert len(cast(list[str], summary["errors"])) == 1


def test_gpu_telemetry_csv_write_failure_stops_without_raising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monitor = GpuTelemetry(
        reports_dir=tmp_path,
        name="write-failure",
        sample_interval=1.0,
    )
    internal = cast(Any, monitor)
    stream = _TestStream()

    class FailingWriter:
        @staticmethod
        def writerow(_row: object) -> None:
            raise OSError("CSV write failed")

    internal._binary = "/gpu"
    internal._file = stream
    internal._writer = FailingWriter()
    internal._state = "running"
    internal._available = True
    monkeypatch.setattr(
        telemetry_module.subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=(
                "2026/08/02 12:00:00.000, 0, GPU-fake, Fake GPU, "
                "75, 32, 12000, 40960, 180.5, 250.0\n"
            ),
            stderr="",
        ),
    )

    assert internal._poll_once() is False
    monitor.stop()

    summary = monitor.summary()
    assert summary["available"] is False
    assert summary["final"] is True
    assert summary["samples"] == 0
    assert stream.closed
    assert "CSV write failed" in cast(str, summary["reason"])


def test_gpu_telemetry_stop_is_bounded_during_inflight_csv_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monitor = GpuTelemetry(
        reports_dir=tmp_path,
        name="write-race",
        sample_interval=1.0,
        poll_timeout=0.01,
    )
    internal = cast(Any, monitor)
    entered = threading.Event()
    release = threading.Event()
    stopped = threading.Event()
    stream = _TestStream()

    class BlockingWriter:
        @staticmethod
        def writerow(_row: object) -> None:
            entered.set()
            if not release.wait(5.0):
                raise AssertionError("test writer was not released")

    internal._binary = "/gpu"
    internal._file = stream
    internal._writer = BlockingWriter()
    internal._state = "running"
    internal._available = True
    monkeypatch.setattr(
        telemetry_module.subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=(
                "2026/08/02 12:00:00.000, 0, GPU-fake, Fake GPU, "
                "75, 32, 12000, 40960, 180.5, 250.0\n"
            ),
            stderr="",
        ),
    )

    def poll_once_and_finish() -> None:
        try:
            internal._poll_once()
        finally:
            internal._finish_stop()

    poll = threading.Thread(target=poll_once_and_finish)
    internal._thread = poll
    poll.start()
    assert entered.wait(1.0)

    stopper = threading.Thread(target=lambda: (monitor.stop(), stopped.set()))
    stopper.start()
    assert stopped.wait(2.0)
    summary = monitor.summary()
    assert summary["final"] is False
    assert summary["ended_at"] is None
    assert not stream.closed

    release.set()
    poll.join(1.0)
    stopper.join(1.0)

    assert not poll.is_alive()
    assert stream.closed
    assert monitor.summary()["final"] is True


def test_gpu_telemetry_stop_timeout_remains_retryable(tmp_path: Path) -> None:
    monitor = GpuTelemetry(
        reports_dir=tmp_path,
        name="retry-stop",
        sample_interval=1.0,
        poll_timeout=0.01,
    )
    internal = cast(Any, monitor)
    stream = _TestStream()

    class RetryableThread:
        join_calls = 0

        def join(self, timeout: float) -> None:
            assert timeout > 0
            self.join_calls += 1

        def is_alive(self) -> bool:
            return self.join_calls == 1

    thread = RetryableThread()
    internal._state = "running"
    internal._available = True
    internal._file = stream
    internal._thread = thread

    monitor.stop()

    first = monitor.summary()
    assert first["final"] is False
    assert first["ended_at"] is None
    assert not stream.closed

    monitor.stop()

    second = monitor.summary()
    assert thread.join_calls == 2
    assert second["final"] is True
    assert second["ended_at"] is not None
    assert stream.closed


def test_gpu_telemetry_close_failure_does_not_replace_primary_error(
    tmp_path: Path,
) -> None:
    monitor = GpuTelemetry(
        reports_dir=tmp_path,
        name="close-failure",
        sample_interval=1.0,
    )
    internal = cast(Any, monitor)
    internal._state = "running"
    internal._file = _TestStream(
        flush_error=OSError("flush failed"),
        close_error=OSError("close failed"),
    )

    with pytest.raises(RuntimeError, match="backend failed"):
        try:
            raise RuntimeError("backend failed")
        finally:
            monitor.stop()

    summary = monitor.summary()
    assert summary["final"] is True
    assert summary["available"] is False
    errors = cast(list[str], summary["errors"])
    assert any("flush failed" in error for error in errors)
    assert any("close failed" in error for error in errors)


def test_gpu_telemetry_errors_are_bounded(tmp_path: Path) -> None:
    monitor = GpuTelemetry(
        reports_dir=tmp_path,
        name="bounded-errors",
        sample_interval=1.0,
    )
    internal = cast(Any, monitor)

    for index in range(12):
        internal._record_failure(f"error-{index}")

    assert monitor.summary()["errors"] == [
        "error-7",
        "error-8",
        "error-9",
        "error-10",
        "error-11",
    ]


@pytest.mark.parametrize("value", ("nan", "inf", "-inf"))
def test_gpu_telemetry_non_finite_metrics_are_missing(value: str) -> None:
    assert telemetry_module._float(value) is None
    json.dumps({"metric": telemetry_module._float(value)}, allow_nan=False)


def test_summarize_gpu_csv_filters_generation_window(tmp_path: Path) -> None:
    path = tmp_path / "gpu_tts.csv"
    path.write_text(
        "sample_time_unix,sample_time_utc,timestamp,index,name,"
        "utilization_gpu_percent,utilization_memory_percent,memory_used_mb,"
        "memory_total_mb,power_draw_w,power_limit_w\n"
        "10,1970-01-01T00:00:10+00:00,t0,2,Fake GPU,5,1,100,40000,40,250\n"
        "20,1970-01-01T00:00:20+00:00,t1,2,Fake GPU,75,30,24000,40000,180,250\n",
        encoding="utf-8",
    )

    summary = summarize_gpu_csv(
        path,
        started_at_unix=15.0,
        ended_at_unix=25.0,
    )

    assert summary["available"] is True
    assert summary["samples"] == 1
    assert summary["duration_seconds"] == 10.0
    utilization = cast(dict[str, float], summary["utilization_gpu_percent"])
    memory_used = cast(dict[str, float], summary["memory_used_mb"])
    assert utilization["mean"] == 75.0
    assert memory_used["max"] == 24000.0


def test_summarize_gpu_csv_reports_empty_window(tmp_path: Path) -> None:
    path = tmp_path / "gpu_tts.csv"
    path.write_text(
        "sample_time_unix,sample_time_utc,timestamp,index,name,"
        "utilization_gpu_percent,utilization_memory_percent,memory_used_mb,"
        "memory_total_mb,power_draw_w,power_limit_w\n"
        "10,1970-01-01T00:00:10+00:00,t0,2,Fake GPU,5,1,100,40000,40,250\n",
        encoding="utf-8",
    )

    summary = summarize_gpu_csv(path, started_at_unix=20.0)

    assert summary["available"] is False
    assert summary["samples"] == 0
    assert summary["reason"] == "no GPU telemetry samples in the requested window"
