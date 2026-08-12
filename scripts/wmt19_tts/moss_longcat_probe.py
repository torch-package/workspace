"""Benchmark explicit WMT19 MOSS and LongCat incremental producers.

The probe writes only below a caller-selected debug resource root. It measures
the two explicit producer runs and read-only fixed-prefix access. No canonical
workspace dataset path is modified unless the caller explicitly passes one as
``--root``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from anydataset.store import MaterializationStatus

from scripts._argparse import (
    non_negative_int,
    optional_positive_int,
    positive_float,
    positive_int,
)
from scripts._io import write_json
from zhuyin.datasets.wmt19 import WMT19
from zhuyin.env import dynamic_home


@dataclass(frozen=True)
class ProbeConfig:
    """Resolved execution settings for one isolated dynamic-view probe."""

    root: Path
    report: Path
    split: str
    devices: str | tuple[str, ...]
    reference_seconds: float | None
    moss_batch_size: int
    token_batch_size: int
    commit_samples: int
    write_workers: int
    write_prefetch: int | None
    access_samples: int
    access_repeats: int
    resume: bool


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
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
        reference_seconds=config.reference_seconds,
    )
    summary: dict[str, object] = {
        "started_at": _timestamp(),
        "config": _config_payload(config),
        "stages": [],
    }
    stages = _stages(summary)

    speech_status, status_elapsed = _timed_status(speech.status)
    stages.append(
        {
            "name": "waveform_preflight_status",
            "seconds": status_elapsed,
            "status": _status_payload(speech_status),
        }
    )
    _validate_initial_status("waveform", speech_status, resume=config.resume)
    if not speech_status.sealed:
        stages.append(
            _produce_until_sealed(
                "waveform_produce",
                speech_status,
                lambda: speech.produce(
                    device=config.devices,
                    max_new_samples=config.commit_samples,
                    batch_size=config.moss_batch_size,
                    commit_samples=config.commit_samples,
                    write_workers=config.write_workers,
                    write_prefetch=config.write_prefetch,
                ),
            )
        )
        speech_status = speech.status()
    _require_sealed("waveform", speech_status)
    stages.append(
        _ready_access_stage(
            "waveform_ready_access",
            speech.load,
            samples=config.access_samples,
            repeats=config.access_repeats,
        )
    )

    tokens = speech.tokenize("longcat")
    token_status, status_elapsed = _timed_status(tokens.status)
    stages.append(
        {
            "name": "longcat_preflight_status",
            "seconds": status_elapsed,
            "status": _status_payload(token_status),
        }
    )
    _validate_initial_status("longcat", token_status, resume=config.resume)
    if not token_status.sealed:
        stages.append(
            _produce_until_sealed(
                "longcat_produce",
                token_status,
                lambda: tokens.produce(
                    device=config.devices,
                    max_new_samples=config.commit_samples,
                    batch_size=config.token_batch_size,
                    commit_samples=config.commit_samples,
                    write_workers=config.write_workers,
                    write_prefetch=config.write_prefetch,
                ),
            )
        )
        token_status = tokens.status()
    _require_sealed("longcat", token_status)
    stages.append(
        _ready_access_stage(
            "longcat_ready_access",
            tokens.load,
            samples=config.access_samples,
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


def _produce_until_sealed(
    name: str,
    initial: MaterializationStatus,
    produce: Callable[[], MaterializationStatus],
) -> dict[str, object]:
    started = time.perf_counter()
    status = initial
    calls = 0
    while not status.sealed:
        previous = status.completed_samples
        status = produce()
        calls += 1
        if status.completed_samples <= previous:
            raise RuntimeError(
                f"{name} producer made no progress: completed={status.completed_samples}, "
                f"expected={status.expected_samples}."
            )
    return {
        "name": name,
        "produce_calls": calls,
        "status": _status_payload(status),
        "seconds": time.perf_counter() - started,
    }


def _ready_access_stage(
    name: str,
    load: Callable[[], Any],
    *,
    samples: int,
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

        prefix = tuple(range(min(count, samples)))
        sequential_seconds = _scalar_access(dataset, prefix, repeats=repeats)

        generator = random.Random(0)
        random_indexes = list(prefix)
        generator.shuffle(random_indexes)
        random_seconds = _scalar_access(dataset, random_indexes, repeats=repeats)

        batch_indexes = _batch_indexes(len(prefix))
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
        "access_samples": len(prefix),
        "sequential": _access_payload(len(prefix) * repeats, sequential_seconds),
        "random": _access_payload(len(random_indexes) * repeats, random_seconds),
        "reordered_duplicate_batch": (
            None if batch_seconds is None else _access_payload(batch_samples, batch_seconds)
        ),
    }


def _scalar_access(
    dataset: Any,
    indexes: Sequence[int],
    *,
    repeats: int,
) -> float:
    started = time.perf_counter()
    for _ in range(repeats):
        for index in indexes:
            _ = dataset[index]
    return time.perf_counter() - started


def _batch_indexes(count: int) -> tuple[int, ...]:
    if count <= 0:
        return ()
    width = min(8, count)
    forward = tuple(range(width))
    return tuple(reversed(forward)) + forward[: max(1, width // 2)]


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
    if resume or (status.completed_samples == 0 and not status.sealed):
        return
    raise RuntimeError(
        f"{name} probe root is not fresh: completed={status.completed_samples}, "
        f"expected={status.expected_samples}, sealed={status.sealed}. "
        "Choose a new --root or pass --resume."
    )


def _require_sealed(name: str, status: MaterializationStatus) -> None:
    if status.sealed and status.completed_samples == status.expected_samples:
        return
    raise RuntimeError(
        f"{name} materialization did not seal: completed={status.completed_samples}, "
        f"expected={status.expected_samples}, sealed={status.sealed}."
    )


def _status_payload(status: MaterializationStatus) -> dict[str, object]:
    return {
        "output_dir": str(status.output_dir),
        "expected_samples": status.expected_samples,
        "completed_samples": status.completed_samples,
        "pending_samples": status.pending_samples,
        "sealed": status.sealed,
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


def _config_payload(config: ProbeConfig) -> dict[str, object]:
    return {
        "root": str(config.root),
        "report": str(config.report),
        "split": config.split,
        "devices": (
            config.devices
            if isinstance(config.devices, str)
            else list(config.devices)
        ),
        "reference_seconds": config.reference_seconds,
        "moss_batch_size": config.moss_batch_size,
        "token_batch_size": config.token_batch_size,
        "commit_samples": config.commit_samples,
        "write_workers": config.write_workers,
        "write_prefetch": config.write_prefetch,
        "access_samples": config.access_samples,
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
        devices=_devices(args.devices),
        reference_seconds=args.reference_seconds,
        moss_batch_size=args.moss_batch_size,
        token_batch_size=args.token_batch_size,
        commit_samples=args.commit_samples,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
        access_samples=args.access_samples,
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
    parser.add_argument("--devices", nargs="+", default=("auto",))
    parser.add_argument("--reference-seconds", type=positive_float)
    parser.add_argument("--moss-batch-size", type=positive_int, default=1)
    parser.add_argument("--token-batch-size", type=positive_int, default=8)
    parser.add_argument("--commit-samples", type=positive_int, default=8)
    parser.add_argument("--write-workers", type=non_negative_int, default=1)
    parser.add_argument("--write-prefetch", type=optional_positive_int)
    parser.add_argument("--access-samples", type=positive_int, default=256)
    parser.add_argument("--access-repeats", type=positive_int, default=20)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def _devices(values: Sequence[str]) -> str | tuple[str, ...]:
    devices = tuple(values)
    if not devices or any(not value for value in devices):
        raise ValueError("probe devices must contain non-empty strings.")
    if "auto" in devices and devices != ("auto",):
        raise ValueError("probe device auto cannot be combined with explicit devices.")
    return devices[0] if len(devices) == 1 else devices


if __name__ == "__main__":
    main()
