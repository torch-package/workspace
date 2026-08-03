from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from scripts.wmt19_tts.telemetry import GpuTelemetry, summarize_gpu_csv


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


def test_gpu_telemetry_collects_csv_and_utilization_summary(tmp_path: Path) -> None:
    fake_nvidia_smi = tmp_path / "nvidia-smi"
    fake_nvidia_smi.write_text(
        "#!/bin/sh\n"
        "printf '%s\n' "
        "'2026/08/02 12:00:00.000, 0, Fake GPU, 75, 32, 12000, 40960, 180.5, 250.0'\n",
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
    assert summary["devices"] == [{"index": "0", "name": "Fake GPU"}]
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
        "'2026/08/02 12:00:00.000, 0, Idle GPU, 0, 1, 10, 40960, 10.0, 250.0' "
        "'2026/08/02 12:00:00.000, 2, Busy GPU, 80, 40, 20000, 40960, 200.0, 250.0'\n",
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
    assert summary["devices"] == [{"index": "2", "name": "Busy GPU"}]
    utilization = cast(dict[str, Any], summary["utilization_gpu_percent"])
    assert utilization["mean"] == 80.0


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
