"""Build cached native WMT19 filter revisions with runtime reports."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anydataset.filter import FilterApplyResult

from scripts.wmt19_tts.telemetry import gpu_monitor
from zhuyin.datasets.wmt19 import wmt19
from zhuyin.env import dynamic_home


@dataclass(frozen=True)
class Config:
    split: str
    reports_dir: Path
    input_id: str | None
    light_processes: int
    batch_size: int
    devices: tuple[str, ...]
    num_workers: int
    read_prefetch: int | None
    commit_samples: int
    max_shard_samples: int
    write_workers: int
    write_prefetch: int | None
    metrics: bool
    rebuild: bool
    gpu_sample_interval: float


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = config_from_args(args)
    config.reports_dir.mkdir(parents=True, exist_ok=True)

    raw_factory = _RawFactory(split=config.split)
    light = wmt19.filter_rule(wmt19.Filter.DEFAULT).apply_with_report(
        dataset_factory=raw_factory,
        labels=wmt19.DEFAULT_FILTER_LABEL,
        input_id=config.input_id,
        metrics=False,
        device=tuple("cpu" for _ in range(config.light_processes)),
        batch_size=1024,
        num_workers=0,
        commit_samples=config.commit_samples,
        max_shard_samples=config.max_shard_samples,
        write_workers=config.write_workers,
        write_prefetch=config.write_prefetch,
        rebuild=config.rebuild,
    )

    with gpu_monitor(
        config.reports_dir,
        "model_v1",
        config.gpu_sample_interval,
    ) as gpu:
        model = wmt19.filter_rule(wmt19.Filter.MODEL_V1).apply_with_report(
            dataset_factory=light.dataset.dataset_factory,
            labels=wmt19.DEFAULT_FILTER_LABEL,
            input_id=config.input_id,
            metrics=config.metrics,
            device=config.devices,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            prefetch_factor=config.read_prefetch,
            commit_samples=config.commit_samples,
            max_shard_samples=config.max_shard_samples,
            write_workers=config.write_workers,
            write_prefetch=config.write_prefetch,
            rebuild=config.rebuild,
        )

    summary = {
        "config": _config(config),
        "lightweight": _result(light),
        "model_v1": _result(model),
        "gpu": gpu.summary(),
    }
    path = config.reports_dir / "summary.json"
    path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


@dataclass(frozen=True)
class _RawFactory:
    split: str

    def __call__(self):
        return wmt19.raw(split=self.split)


def _result(result: FilterApplyResult) -> dict[str, Any]:
    dataset = result.dataset
    report = result.report
    return {
        "available_counts": dict(dataset.available_counts),
        "cache_hit": report.cache_hit,
        "cache_path": str(dataset.cache_path),
        "counts": dict(dataset.counts),
        "elapsed_seconds": report.elapsed_seconds,
        "logs_dir": None if report.logs_dir is None else str(report.logs_dir),
        "metrics_path": None if dataset.metrics_path is None else str(dataset.metrics_path),
        "sample_count": report.sample_count,
        "samples_per_second": report.samples_per_second,
    }


def _config(config: Config) -> dict[str, Any]:
    return {
        "batch_size": config.batch_size,
        "commit_samples": config.commit_samples,
        "dataset_revision": wmt19.DEFAULT_DATASET_REVISION,
        "devices": list(config.devices),
        "filter": wmt19.Filter.MODEL_V1.value,
        "input_id": config.input_id,
        "light_processes": config.light_processes,
        "max_shard_samples": config.max_shard_samples,
        "metrics": config.metrics,
        "num_workers": config.num_workers,
        "read_prefetch": config.read_prefetch,
        "rebuild": config.rebuild,
        "reports_dir": str(config.reports_dir),
        "split": config.split,
        "write_prefetch": config.write_prefetch,
        "write_workers": config.write_workers,
    }


def config_from_args(args: argparse.Namespace) -> Config:
    if args.light_processes <= 0:
        raise ValueError("light-processes must be positive.")
    devices = tuple(item.strip() for item in args.devices.split(",") if item.strip())
    if not devices:
        raise ValueError("devices must contain at least one device.")
    reports_dir = (
        args.reports_dir
        if args.reports_dir is not None
        else dynamic_home() / "debug" / "wmt19" / "model_v1" / _split_name(args.split)
    )
    return Config(
        split=args.split,
        reports_dir=reports_dir,
        input_id=args.input_id,
        light_processes=args.light_processes,
        batch_size=args.batch_size,
        devices=devices,
        num_workers=args.num_workers,
        read_prefetch=args.read_prefetch,
        commit_samples=args.commit_samples,
        max_shard_samples=args.max_shard_samples,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
        metrics=args.metrics,
        rebuild=args.rebuild,
        gpu_sample_interval=args.gpu_sample_interval,
    )


def _split_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the native WMT19 zh-en model_v1 filter cache."
    )
    parser.add_argument("--split", default=wmt19.DEFAULT_SPLIT)
    parser.add_argument("--reports-dir", type=Path)
    parser.add_argument("--input-id")
    parser.add_argument("--light-processes", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--devices", default="cuda:0,cuda:1,cuda:2,cuda:3")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--read-prefetch", type=int)
    parser.add_argument("--commit-samples", type=int, default=4096)
    parser.add_argument("--max-shard-samples", type=int, default=250_000)
    parser.add_argument("--write-workers", type=int, default=4)
    parser.add_argument("--write-prefetch", type=int, default=8)
    parser.add_argument(
        "--metrics",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--gpu-sample-interval", type=float, default=2.0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
