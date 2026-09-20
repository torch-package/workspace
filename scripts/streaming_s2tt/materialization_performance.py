"""Benchmark the asynchronous StreamingS2TT materialization entrance.

The benchmark deliberately uses a deterministic, CPU-only provider.  It measures
the workspace/AnyDataset lifecycle (producer, fragment publication, and
readers), not force alignment or MT model throughput.  A real S2TT provider can
be substituted later while keeping the report schema and job entry unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from anydataset.dataset import DatasetUniverse
from anydataset.runtime import ProducerHandle, Runtime
from anydataset.store import ViewMaterializationOptions

from scripts._argparse import positive_int
from scripts.streaming_s2tt.fixture import (
    fixture_provider_factory,
    fixture_source_factory,
)
from zhuyin.datasets.streaming_s2tt import ProviderFactory, StreamingS2TT


@dataclass(frozen=True)
class BenchmarkConfig:
    output_root: Path
    run_name: str
    sample_counts: tuple[int, ...]
    fragment_samples: tuple[int, ...]
    batch_size: int
    text_chars: int
    device: str
    poll_interval: float
    timeout: float


def _resource(
    root: Path,
    *,
    run_name: str,
    mode: str,
    sample_count: int,
    text_chars: int,
) -> StreamingS2TT:
    # A partial is pickle-safe and avoids a closure when ``start`` uses spawn.
    from functools import partial

    return StreamingS2TT(
        source_factory=partial(fixture_source_factory, sample_count, text_chars),
        source_id=(f"fixture-{_safe_id(run_name)}-{mode}-{sample_count}-{text_chars}"),
        root=root,
    )


def _safe_id(value: str) -> str:
    """Keep a run name safe for AnyDataset source/staging path components."""

    cleaned = "".join(char if char.isalnum() or char in "-_" else "_" for char in value)
    return cleaned or "run"


def _options(fragment_samples: int, batch_size: int) -> ViewMaterializationOptions:
    return ViewMaterializationOptions(
        fragment_samples=fragment_samples,
        # The fixture is intentionally single-process so the report isolates
        # materializer and publisher costs from DataLoader worker startup.
        num_workers=0,
        prefetch_factor=None,
        write_workers=0,
        write_prefetch=None,
        batch_size=batch_size,
        # The US task launcher runs the fixture from a mounted checkout.  Fork
        # keeps the process entrance available on this CPU-only path; the
        # single writer avoids inheriting an active Arrow writer pool.
        runtime=Runtime(process_start_method="fork"),
    )


def _read_metrics(resource: StreamingS2TT) -> dict[str, Any]:
    open_started = time.perf_counter()
    reader = cast("DatasetUniverse", resource.load())
    open_seconds = time.perf_counter() - open_started
    try:
        length_started = time.perf_counter()
        length = len(reader)
        length_seconds = time.perf_counter() - length_started
    finally:
        reader.close()
    live_started = time.perf_counter()
    live_reader = cast("DatasetUniverse", resource.open_live(timeout=0.0, poll_interval=0.001))
    live_open_seconds = time.perf_counter() - live_started
    try:
        live_length_started = time.perf_counter()
        live_length = len(live_reader)
        live_length_seconds = time.perf_counter() - live_length_started
        live_sealed = live_reader.sealed
    finally:
        live_reader.close()
    return {
        "load_open_seconds": open_seconds,
        "load_len_seconds": length_seconds,
        "load_samples": length,
        "live_open_seconds": live_open_seconds,
        "live_len_seconds": live_length_seconds,
        "live_samples": live_length,
        "live_sealed": live_sealed,
    }


def _run_sync(
    config: BenchmarkConfig,
    *,
    sample_count: int,
    fragment_samples: int,
) -> dict[str, Any]:
    root = config.output_root / f"sync-n{sample_count}-f{fragment_samples}"
    resource = _resource(
        root,
        run_name=config.run_name,
        mode="sync",
        sample_count=sample_count,
        text_chars=config.text_chars,
    )
    started = time.perf_counter()
    rounds = 0
    status = resource.status()
    while not status.sealed:
        before = status.completed_samples
        resource.produce(
            cast("ProviderFactory", fixture_provider_factory),
            device=config.device,
            max_new_samples=fragment_samples,
            options=_options(fragment_samples, config.batch_size),
        )
        rounds += 1
        status = resource.status()
        if status.completed_samples <= before and not status.sealed:
            raise RuntimeError(f"sync producer made no progress at {before}/{sample_count} samples")
    elapsed = time.perf_counter() - started
    result = {
        "mode": "produce",
        "sample_count": sample_count,
        "fragment_samples": fragment_samples,
        "producer_rounds": rounds,
        "elapsed_seconds": elapsed,
        "samples_per_second": sample_count / elapsed if elapsed else None,
        "status": status.to_dict(),
        "read": _read_metrics(resource),
    }
    return result


def _observe_live(
    resource: StreamingS2TT,
    *,
    handle: ProducerHandle[Any],
    expected: int,
    poll_interval: float,
    timeout: float,
    require_sealed: bool,
) -> tuple[dict[str, Any], Any]:
    reader = cast(
        "DatasetUniverse", resource.open_live(timeout=timeout, poll_interval=poll_interval)
    )
    started = time.perf_counter()
    transitions: list[dict[str, Any]] = []
    previous = -1
    producer_status: Any | None = None
    while True:
        if handle.done and not reader.sealed:
            # Surface a child-process/provider error immediately instead of
            # waiting for the live-reader timeout with no catalog progress.
            # A live reader opened before the first catalog can retain an
            # unsealed snapshot even after the producer publishes the sealed
            # catalog; the terminal producer status is authoritative then.
            producer_status = handle.wait(timeout=0.0)
        committed = len(reader)
        if committed != previous:
            transitions.append(
                {
                    "samples": committed,
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
            previous = committed
        # A live reader may keep its original unsealed snapshot even after the
        # producer has committed this bounded window.  For a per-fragment
        # observation, the committed watermark is sufficient; the subsequent
        # handle.wait() and resource.status() establish producer completion and
        # final catalog sealing.  The stricter branch is retained for callers
        # that explicitly request sealed-reader confirmation.
        if committed >= expected and (
            not require_sealed
            or reader.sealed
            or (producer_status is not None and producer_status.sealed)
        ):
            break
        if time.perf_counter() - started > timeout:
            raise TimeoutError(f"live reader did not reach {expected} samples within {timeout}s")
        time.sleep(poll_interval)
    elapsed = time.perf_counter() - started
    reader_sealed = reader.sealed
    reader.close()
    return (
        {
            "live_elapsed_seconds": elapsed,
            "live_samples_per_second": expected / elapsed if elapsed else None,
            "reader_sealed": reader_sealed,
            "producer_sealed_fallback": (producer_status is not None and producer_status.sealed),
            "watermark_transitions": transitions,
        },
        None,
    )


def _run_async(
    config: BenchmarkConfig,
    *,
    sample_count: int,
    fragment_samples: int,
) -> dict[str, Any]:
    root = config.output_root / f"async-n{sample_count}-f{fragment_samples}"
    resource = _resource(
        root,
        run_name=config.run_name,
        mode="async",
        sample_count=sample_count,
        text_chars=config.text_chars,
    )
    started = time.perf_counter()
    launch_seconds = 0.0
    rounds = 0
    live_elapsed = 0.0
    live_transitions: list[dict[str, Any]] = []
    while True:
        before_status = resource.status()
        before = before_status.completed_samples
        if before_status.sealed:
            break
        launch_started = time.perf_counter()
        handle = resource.start(
            cast("ProviderFactory", fixture_provider_factory),
            device=config.device,
            max_new_samples=fragment_samples,
            options=_options(fragment_samples, config.batch_size),
        )
        launch_seconds += time.perf_counter() - launch_started
        target = min(sample_count, before + fragment_samples)
        part_metrics, _ = _observe_live(
            resource,
            handle=handle,
            expected=target,
            poll_interval=config.poll_interval,
            timeout=config.timeout,
            require_sealed=False,
        )
        handle.wait(timeout=config.timeout)
        observed = resource.status()
        rounds += 1
        live_elapsed += part_metrics["live_elapsed_seconds"]
        live_transitions.extend(part_metrics["watermark_transitions"])
        if observed.sealed:
            break
        if observed.completed_samples <= before:
            raise RuntimeError(
                f"async producer made no progress at {before}/{sample_count} samples"
            )
    status = resource.status()
    elapsed = time.perf_counter() - started
    return {
        "mode": "start",
        "sample_count": sample_count,
        "fragment_samples": fragment_samples,
        "producer_rounds": rounds,
        "launch_seconds": launch_seconds,
        "elapsed_seconds": elapsed,
        "samples_per_second": sample_count / elapsed if elapsed else None,
        "status": status.to_dict(),
        "live": {
            "live_elapsed_seconds": live_elapsed,
            "live_samples_per_second": sample_count / live_elapsed if live_elapsed else None,
            "watermark_transitions": live_transitions,
        },
        "read": _read_metrics(resource),
    }


def _parse_positive_csv(value: str) -> tuple[int, ...]:
    values = tuple(positive_int(part.strip()) for part in value.split(","))
    if not values:
        raise ValueError("at least one benchmark size is required")
    return values


def _default_run_name() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def run(config: BenchmarkConfig) -> dict[str, Any]:
    output_dir = config.output_root / config.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    for sample_count in config.sample_counts:
        for fragment_samples in config.fragment_samples:
            cases.append(
                _run_sync(
                    BenchmarkConfig(
                        output_root=output_dir,
                        run_name=config.run_name,
                        sample_counts=config.sample_counts,
                        fragment_samples=config.fragment_samples,
                        batch_size=config.batch_size,
                        text_chars=config.text_chars,
                        device=config.device,
                        poll_interval=config.poll_interval,
                        timeout=config.timeout,
                    ),
                    sample_count=sample_count,
                    fragment_samples=fragment_samples,
                )
            )
            cases.append(
                _run_async(
                    BenchmarkConfig(
                        output_root=output_dir,
                        run_name=config.run_name,
                        sample_counts=config.sample_counts,
                        fragment_samples=config.fragment_samples,
                        batch_size=config.batch_size,
                        text_chars=config.text_chars,
                        device=config.device,
                        poll_interval=config.poll_interval,
                        timeout=config.timeout,
                    ),
                    sample_count=sample_count,
                    fragment_samples=fragment_samples,
                )
            )
    report: dict[str, Any] = {
        "schema": "s2tt-streaming-materialization-performance-v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "run_name": config.run_name,
        "host": platform.node(),
        "python": sys.version,
        "device_argument": config.device,
        "fixture": {
            "sample_counts": list(config.sample_counts),
            "fragment_samples": list(config.fragment_samples),
            "batch_size": config.batch_size,
            "text_chars": config.text_chars,
            "provider": "deterministic-echo",
            "model_time_included": False,
        },
        "environment": {
            "location": os.environ.get("LOCATION"),
            "dynamic_home": os.environ.get("DYNAMIC_HOME"),
            "anydataset_home": os.environ.get("ANYDATASET_HOME"),
        },
        "cases": cases,
    }
    report_path = output_dir / "report.json"
    report["report_path"] = str(report_path)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-name", default=_default_run_name())
    parser.add_argument("--sample-counts", default="128,512")
    parser.add_argument("--fragment-samples", default="32,128")
    parser.add_argument("--batch-size", type=positive_int, default=1)
    parser.add_argument("--text-chars", type=positive_int, default=96)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--poll-interval", type=float, default=0.01)
    parser.add_argument("--timeout", type=positive_int, default=300)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    output_root = args.output_root
    if output_root is None:
        dynamic_home = os.environ.get("DYNAMIC_HOME")
        if not dynamic_home:
            raise RuntimeError("DYNAMIC_HOME must be set by jobs/env.sh")
        output_root = Path(dynamic_home) / "debug" / "s2tt-streaming-materialization"
    config = BenchmarkConfig(
        output_root=output_root.expanduser(),
        run_name=args.run_name,
        sample_counts=_parse_positive_csv(args.sample_counts),
        fragment_samples=_parse_positive_csv(args.fragment_samples),
        batch_size=args.batch_size,
        text_chars=args.text_chars,
        device=args.device,
        poll_interval=args.poll_interval,
        timeout=float(args.timeout),
    )
    report = run(config)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
