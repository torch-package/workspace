"""Benchmark the dynamic WMT19 MOSS and LongCat view chain.

The probe writes only below a caller-selected debug resource root. It measures
online open/model-load latency, first-sample latency, full-universe background
drain, explicit canonical publication, and ready-store scalar/batch access.
No canonical workspace dataset path is modified unless the caller explicitly
passes one as ``--root``.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from anydataset.store import MaterializationStatus
from anydataset.types import AudioItem, AudioMeta, Modality, Role, Sample

from scripts.wmt19_tts.io import write_json
from scripts.wmt19_tts.telemetry import gpu_monitor
from zhuyin.datasets.wmt19 import WMT19
from zhuyin.env import context, dynamic_home


@dataclass(frozen=True)
class ProbeConfig:
    """Resolved execution settings for one isolated dynamic-view probe."""

    root: Path
    report: Path
    split: str
    device: str
    devices: str
    reference_seconds: float | None
    moss_batch_size: int
    token_batch_size: int
    commit_samples: int
    write_workers: int
    write_prefetch: int | None
    gpu_sample_interval: float
    access_repeats: int
    resume: bool


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        config = config_from_args(args)
        summary = run_probe(config)
    write_json(config.report, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def run_probe(config: ProbeConfig) -> dict[str, object]:
    """Run the complete MOSS -> LongCat dynamic-view performance probe."""

    config.report.parent.mkdir(parents=True, exist_ok=True)
    speech = WMT19(split=config.split).synthesize(
        "moss",
        root=config.root,
        device=config.device,
        reference_seconds=config.reference_seconds,
    )
    summary: dict[str, object] = {
        "started_at": _timestamp(),
        "config": _config_payload(config),
        "stages": [],
    }
    stages = _stages(summary)

    speech_status, status_seconds = _timed_status(speech.status)
    stages.append(
        {
            "name": "waveform_preflight_status",
            "seconds": status_seconds,
            "status": _status_payload(speech_status),
        }
    )
    _validate_initial_status("waveform", speech_status, resume=config.resume)
    if not speech_status.finalized and speech_status.completed == 0:
        stages.append(
            _online_stage(
                "waveform_online",
                speech.load,
                reports_dir=config.report.parent,
                device=config.device,
                gpu_sample_interval=config.gpu_sample_interval,
                outputs_per_sample=2,
            )
        )
        speech_status = speech.status()
    if not speech_status.finalized:
        stages.append(
            _finalize_stage(
                "waveform_finalize",
                lambda: speech.finalize(
                    devices=config.devices,
                    batch_size=config.moss_batch_size,
                    commit_samples=config.commit_samples,
                    write_workers=config.write_workers,
                    write_prefetch=config.write_prefetch,
                ),
            )
        )
        speech_status = speech.status()
    _require_finalized("waveform", speech_status)
    stages.append(
        _ready_access_stage(
            "waveform_ready_access",
            speech.load,
            repeats=config.access_repeats,
        )
    )

    tokens = speech.tokenize("longcat")
    token_status, status_seconds = _timed_status(tokens.status)
    stages.append(
        {
            "name": "longcat_preflight_status",
            "seconds": status_seconds,
            "status": _status_payload(token_status),
        }
    )
    _validate_initial_status("longcat", token_status, resume=config.resume)
    if not token_status.finalized and token_status.completed == 0:
        stages.append(
            _online_stage(
                "longcat_online",
                lambda: tokens.load(device=config.device),
                reports_dir=config.report.parent,
                device=config.device,
                gpu_sample_interval=config.gpu_sample_interval,
                outputs_per_sample=2,
            )
        )
        token_status = tokens.status()
    if not token_status.finalized:
        stages.append(
            _finalize_stage(
                "longcat_finalize",
                lambda: tokens.finalize(
                    devices=config.devices,
                    batch_size=config.token_batch_size,
                    commit_samples=config.commit_samples,
                    write_workers=config.write_workers,
                    write_prefetch=config.write_prefetch,
                ),
            )
        )
        token_status = tokens.status()
    _require_finalized("longcat", token_status)
    stages.append(
        _ready_access_stage(
            "longcat_ready_access",
            lambda: tokens.load(device="cpu"),
            repeats=config.access_repeats,
        )
    )

    summary.update(
        ended_at=_timestamp(),
        waveform_status=_status_payload(speech_status),
        longcat_status=_status_payload(token_status),
        storage={
            "waveform": _storage_payload(speech_status.output_dir),
            "longcat": _storage_payload(token_status.output_dir),
        },
    )
    return summary


def _online_stage(
    name: str,
    load: Callable[[], Any],
    *,
    reports_dir: Path,
    device: str,
    gpu_sample_interval: float,
    outputs_per_sample: int,
) -> dict[str, object]:
    _sync(device)
    started = time.perf_counter()
    dataset: Any | None = None
    first_summary: dict[str, object] | None = None
    count = 0
    completed_after_first: int | None = None
    with gpu_monitor(reports_dir, name, gpu_sample_interval) as monitor:
        opened_dataset = load()
        dataset = opened_dataset
        _sync(device)
        opened = time.perf_counter()
        try:
            count = len(opened_dataset)
            if count > 0:
                first = opened_dataset[0]
                _sync(device)
                first_done = time.perf_counter()
                first_summary = _sample_summary(first)
                value = getattr(opened_dataset, "completed_count", None)
                if type(value) is int:
                    completed_after_first = value
            else:
                first_done = opened
            close = getattr(opened_dataset, "close", None)
            if not callable(close):
                raise TypeError(f"{name} dataset must expose close().")
            close()
            dataset = None
            _sync(device)
            closed = time.perf_counter()
        finally:
            if dataset is not None:
                close = getattr(dataset, "close", None)
                if callable(close):
                    close()
    gpu = monitor.summary()
    transform_seconds = closed - opened
    _release_device(device)
    return {
        "name": name,
        "sample_count": count,
        "open_seconds": opened - started,
        "first_sample_seconds": first_done - opened,
        "close_drain_seconds": closed - first_done,
        "transform_seconds": transform_seconds,
        "total_seconds": closed - started,
        "samples_per_second": _rate(count, transform_seconds),
        "outputs_per_second": _rate(count * outputs_per_sample, transform_seconds),
        "completed_after_first": completed_after_first,
        "first_sample": first_summary,
        "gpu": gpu,
    }


def _finalize_stage(name: str, finalize: Callable[[], Path]) -> dict[str, object]:
    started = time.perf_counter()
    path = finalize()
    return {
        "name": name,
        "path": str(path),
        "seconds": time.perf_counter() - started,
    }


def _ready_access_stage(
    name: str,
    load: Callable[[], Any],
    *,
    repeats: int,
) -> dict[str, object]:
    started = time.perf_counter()
    dataset = load()
    opened = time.perf_counter()
    try:
        count = len(dataset)
        first_seconds: float | None = None
        if count > 0:
            first_started = time.perf_counter()
            _ = dataset[0]
            first_seconds = time.perf_counter() - first_started

        sequential = tuple(range(count)) * repeats
        sequential_seconds = _scalar_access(dataset, sequential)

        generator = random.Random(0)
        random_indexes = list(sequential)
        generator.shuffle(random_indexes)
        random_seconds = _scalar_access(dataset, random_indexes)

        batch_indexes = _batch_indexes(count)
        batch_seconds: float | None = None
        batch_samples = 0
        getitems = getattr(dataset, "__getitems__", None)
        if batch_indexes and callable(getitems):
            batch_started = time.perf_counter()
            for _ in range(repeats):
                values = getitems(batch_indexes)
                if not isinstance(values, Sequence):
                    raise TypeError("Ready batch access must return a sample sequence.")
                if len(values) != len(batch_indexes):
                    raise RuntimeError("Ready batch access returned the wrong sample count.")
            batch_seconds = time.perf_counter() - batch_started
            batch_samples = len(batch_indexes) * repeats
    finally:
        close = getattr(dataset, "close", None)
        if callable(close):
            close()
    return {
        "name": name,
        "sample_count": count,
        "open_seconds": opened - started,
        "cold_first_scalar_seconds": first_seconds,
        "sequential": _access_payload(len(sequential), sequential_seconds),
        "random": _access_payload(len(random_indexes), random_seconds),
        "reordered_duplicate_batch": (
            None if batch_seconds is None else _access_payload(batch_samples, batch_seconds)
        ),
    }


def _scalar_access(dataset: Any, indexes: Sequence[int]) -> float:
    started = time.perf_counter()
    for index in indexes:
        _ = dataset[index]
    return time.perf_counter() - started


def _batch_indexes(count: int) -> tuple[int, ...]:
    if count <= 0:
        return ()
    width = min(8, count)
    forward = tuple(range(width))
    return tuple(reversed(forward)) + forward[: max(1, width // 2)]


def _sample_summary(sample: Sample) -> dict[str, object]:
    audio: dict[str, object] = {}
    for role in (Role.SOURCE, Role.TARGET, Role.DEFAULT):
        item = sample.get((role, Modality.AUDIO))
        if not isinstance(item, AudioItem):
            continue
        views = {
            getattr(view, "value", str(view)): _value_summary(value)
            for view, value in item.views.items()
        }
        duration = item.meta.get(AudioMeta.DURATION)
        audio[role.value] = {
            "views": views,
            "duration_seconds": duration if isinstance(duration, (int, float)) else None,
        }
    return {"audio": audio}


def _value_summary(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
    if isinstance(value, Mapping):
        return {str(key): _value_summary(item) for key, item in value.items()}
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], torch.Tensor)
        and type(value[1]) is int
    ):
        return {
            "waveform": _value_summary(value[0]),
            "sample_rate": value[1],
        }
    return {"type": type(value).__name__}


def _timed_status(
    status: Callable[[], MaterializationStatus],
) -> tuple[MaterializationStatus, float]:
    started = time.perf_counter()
    value = status()
    return value, time.perf_counter() - started


def _validate_initial_status(
    name: str,
    status: MaterializationStatus,
    *,
    resume: bool,
) -> None:
    if resume or (status.completed == 0 and not status.finalized):
        return
    raise RuntimeError(
        f"{name} probe root is not fresh: completed={status.completed}, "
        f"expected={status.expected}, finalized={status.finalized}. "
        "Choose a new --root or pass --resume."
    )


def _require_finalized(name: str, status: MaterializationStatus) -> None:
    if status.finalized and status.completed == status.expected:
        return
    raise RuntimeError(
        f"{name} materialization did not finalize: completed={status.completed}, "
        f"expected={status.expected}, finalized={status.finalized}."
    )


def _status_payload(status: MaterializationStatus) -> dict[str, object]:
    return {
        "output_dir": str(status.output_dir),
        "expected": status.expected,
        "completed": status.completed,
        "pending": status.pending,
        "finalized": status.finalized,
    }


def _storage_payload(path: Path) -> dict[str, object]:
    files = [entry for entry in path.rglob("*") if entry.is_file()]
    return {
        "path": str(path),
        "files": len(files),
        "bytes": sum(entry.stat().st_size for entry in files),
    }


def _access_payload(samples: int, seconds: float) -> dict[str, object]:
    return {
        "samples": samples,
        "seconds": seconds,
        "samples_per_second": _rate(samples, seconds),
    }


def _rate(count: int, seconds: float) -> float | None:
    if seconds <= 0:
        return None
    return count / seconds


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(torch.device(device))


def _release_device(device: str) -> None:
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _config_payload(config: ProbeConfig) -> dict[str, object]:
    return {
        "root": str(config.root),
        "report": str(config.report),
        "split": config.split,
        "device": config.device,
        "devices": config.devices,
        "reference_seconds": config.reference_seconds,
        "moss_batch_size": config.moss_batch_size,
        "token_batch_size": config.token_batch_size,
        "commit_samples": config.commit_samples,
        "write_workers": config.write_workers,
        "write_prefetch": config.write_prefetch,
        "gpu_sample_interval": config.gpu_sample_interval,
        "access_repeats": config.access_repeats,
        "resume": config.resume,
    }


def _stages(summary: dict[str, object]) -> list[dict[str, object]]:
    value = summary["stages"]
    if not isinstance(value, list):
        raise TypeError("Probe summary stages must be a list.")
    return value


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()


def config_from_args(args: argparse.Namespace) -> ProbeConfig:
    root = args.root
    if root is None:
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        root = dynamic_home() / "debug" / "wmt19_dynamic_view_performance" / run_id / "moss_tts"
    root = Path(root).expanduser()
    report = (
        Path(args.report).expanduser()
        if args.report is not None
        else root.parent / "reports" / "summary.json"
    )
    return ProbeConfig(
        root=root,
        report=report,
        split=args.split,
        device=args.device,
        devices=args.devices or args.device,
        reference_seconds=args.reference_seconds,
        moss_batch_size=args.moss_batch_size,
        token_batch_size=args.token_batch_size,
        commit_samples=args.commit_samples,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
        gpu_sample_interval=args.gpu_sample_interval,
        access_repeats=args.access_repeats,
        resume=args.resume,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark WMT19().synthesize('moss').tokenize('longcat')."
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--split", default="train[:4]")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices")
    parser.add_argument("--reference-seconds", type=float)
    parser.add_argument("--moss-batch-size", type=int, default=1)
    parser.add_argument("--token-batch-size", type=int, default=8)
    parser.add_argument("--commit-samples", type=int, default=8)
    parser.add_argument("--write-workers", type=int, default=1)
    parser.add_argument("--write-prefetch", type=int)
    parser.add_argument("--gpu-sample-interval", type=float, default=1.0)
    parser.add_argument("--access-repeats", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
