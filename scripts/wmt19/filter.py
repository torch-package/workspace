"""Build cached native WMT19 filter revisions with runtime reports."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from anydataset.filter import FilterApplyResult
from anydataset.types import Modality, Role, Sample, TextItem, TextView

from scripts.wmt19_tts.telemetry import gpu_monitor
from zhuyin.datasets.wmt19 import wmt19
from zhuyin.env import dynamic_home


@dataclass(frozen=True)
class Config:
    split: str
    filter: wmt19.Filter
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
    audit_samples_per_label: int


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = config_from_args(args)
    config.reports_dir.mkdir(parents=True, exist_ok=True)

    raw_factory = _RawFactory(split=config.split)
    light = None
    model_input = raw_factory
    if config.filter == wmt19.Filter.MODEL_V1:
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
        model_input = light.dataset.dataset_factory

    with gpu_monitor(
        config.reports_dir,
        config.filter.value,
        config.gpu_sample_interval,
    ) as gpu:
        model = wmt19.filter_rule(config.filter).apply_with_report(
            dataset_factory=model_input,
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

    summary: dict[str, Any] = {
        "config": _config(config),
        config.filter.value: _result(model),
        "gpu": gpu.summary(),
    }
    if light is not None:
        summary["lightweight"] = _result(light)
    if config.audit_samples_per_label > 0:
        summary["audit"] = _audit(
            model,
            config.reports_dir,
            samples_per_label=config.audit_samples_per_label,
        )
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
        "audit_samples_per_label": config.audit_samples_per_label,
        "commit_samples": config.commit_samples,
        "dataset_revision": wmt19.DEFAULT_DATASET_REVISION,
        "devices": list(config.devices),
        "filter": config.filter.value,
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
    if args.audit_samples_per_label < 0:
        raise ValueError("audit-samples-per-label must be non-negative.")
    if args.audit_samples_per_label > 0 and not args.metrics:
        raise ValueError("audit samples require metrics; remove --no-metrics.")
    reports_dir = (
        args.reports_dir
        if args.reports_dir is not None
        else dynamic_home() / "debug" / "wmt19" / args.filter.value / _split_name(args.split)
    )
    return Config(
        split=args.split,
        filter=args.filter,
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
        audit_samples_per_label=args.audit_samples_per_label,
    )


def _split_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a native WMT19 zh-en model filter cache.")
    parser.add_argument("--split", default=wmt19.DEFAULT_SPLIT)
    parser.add_argument(
        "--filter",
        type=wmt19.Filter,
        choices=(wmt19.Filter.MODEL_V1, wmt19.Filter.MODEL_V2),
        default=wmt19.Filter.MODEL_V1,
    )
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
    parser.add_argument("--audit-samples-per-label", type=int, default=0)
    return parser.parse_args(argv)


@dataclass
class _ScoreStats:
    count: int = 0
    missing: int = 0
    total: float = 0.0
    minimum: float | None = None
    maximum: float | None = None
    histogram: list[int] = field(default_factory=lambda: [0] * 20)

    def add(self, value: object) -> None:
        if value is None:
            self.missing += 1
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("audit bicleaner_score must be numeric or None.")
        score = float(value)
        if not 0.0 <= score <= 1.0:
            raise ValueError("audit bicleaner_score must be between zero and one.")
        self.count += 1
        self.total += score
        self.minimum = score if self.minimum is None else min(self.minimum, score)
        self.maximum = score if self.maximum is None else max(self.maximum, score)
        self.histogram[min(int(score * len(self.histogram)), len(self.histogram) - 1)] += 1

    def summary(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "missing": self.missing,
            "mean": None if self.count == 0 else self.total / self.count,
            "min": self.minimum,
            "max": self.maximum,
            "histogram_width": 1.0 / len(self.histogram),
            "histogram": self.histogram,
        }


def _audit(
    result: FilterApplyResult,
    reports_dir: Path,
    *,
    samples_per_label: int,
) -> dict[str, Any]:
    dataset = result.dataset
    randomizer = random.Random(0)
    seen: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    flag_counts: Counter[str] = Counter()
    label_flag_counts: dict[str, Counter[str]] = {}
    score_stats: dict[str, _ScoreStats] = {}
    selected: dict[str, list[dict[str, Any]]] = {}
    for row in dataset.iter_metrics():
        index, label, metrics = _metric_row(row)
        seen[label] += 1
        label_counts[label] += 1
        stats = score_stats.setdefault(label, _ScoreStats())
        stats.add(metrics.get("bicleaner_score"))
        flags = _metric_flags(metrics)
        flag_counts.update(flags)
        label_flag_counts.setdefault(label, Counter()).update(flags)

        candidate = {
            "index": index,
            "label": label,
            "metrics": metrics,
        }
        reservoir = selected.setdefault(label, [])
        if len(reservoir) < samples_per_label:
            reservoir.append(candidate)
            continue
        replacement = randomizer.randrange(seen[label])
        if replacement < samples_per_label:
            reservoir[replacement] = candidate

    audit_path = reports_dir / "sample_audit.jsonl"
    candidates = sorted(
        (sample for rows in selected.values() for sample in rows),
        key=lambda row: (str(row["label"]), int(row["index"])),
    )
    samples: list[dict[str, Any]] = []
    for candidate in candidates:
        index = int(candidate["index"])
        sample = dataset.base[index]
        samples.append(
            {
                **candidate,
                "source": _sample_text(sample, Role.SOURCE),
                "target": _sample_text(sample, Role.TARGET),
            }
        )
    audit_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in samples),
        encoding="utf-8",
    )
    return {
        "sample_audit_path": str(audit_path),
        "samples_per_label": samples_per_label,
        "label_counts": dict(label_counts),
        "flag_counts": dict(flag_counts.most_common()),
        "label_flag_counts": {
            label: dict(counts.most_common()) for label, counts in label_flag_counts.items()
        },
        "scores": {label: stats.summary() for label, stats in score_stats.items()},
    }


def _metric_row(row: Mapping[str, Any]) -> tuple[int, str, Mapping[str, Any]]:
    index = row.get("index")
    label = row.get("label")
    metrics = row.get("metrics")
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError("filter metric index must be an integer.")
    if not isinstance(label, str) or not label:
        raise TypeError("filter metric label must be a non-empty string.")
    if not isinstance(metrics, Mapping):
        raise TypeError("filter metric payload must be a mapping.")
    return index, label, metrics


def _metric_flags(metrics: Mapping[str, Any]) -> list[str]:
    flags = metrics.get("flags", [])
    if not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags):
        raise TypeError("filter metric flags must be a list of strings.")
    return flags


def _sample_text(sample: Sample, role: Role) -> str:
    item = sample.get((role, Modality.TEXT))
    if not isinstance(item, TextItem):
        return ""
    value = item.views.get(TextView.TEXT)
    return value if isinstance(value, str) else ""


if __name__ == "__main__":
    main()
