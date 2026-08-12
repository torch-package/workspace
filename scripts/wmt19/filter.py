"""Produce published WMT19 filter decisions and report policy selection."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from anydataset.dataset import MapStyleABC, SampleIdentity
from anydataset.filter import DecisionStatus, DecisionView, FilterFactory
from anydataset.types import Modality, Role, Sample, TextItem, TextView

from scripts._telemetry import gpu_monitor
from zhuyin import _runtime
from zhuyin.datasets.wmt19 import wmt19
from zhuyin.datasets.wmt19._filter_policy import (
    FILTER_OVERRIDES,
    Execution,
    Policy,
    Stage,
    policy,
)
from zhuyin.env import dynamic_home


@dataclass(frozen=True)
class Config:
    split: str
    filter: wmt19.Filter
    reports_dir: Path
    light_processes: int
    batch_size: int
    devices: str | tuple[str, ...]
    num_workers: int
    read_prefetch: int | None
    commit_samples: int
    max_shard_samples: int
    write_workers: int
    write_prefetch: int | None
    gpu_sample_interval: float
    audit_samples_per_label: int


@dataclass(frozen=True)
class Production:
    decisions: tuple[DecisionView, ...]
    statuses: tuple[tuple[str, DecisionStatus], ...]
    selected_samples: int


@dataclass(frozen=True)
class StageRuntime:
    """One stage implementation and its frozen worker devices."""

    devices: tuple[str, ...]
    factory: FilterFactory


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_args(parse_args(argv))
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    resource = wmt19.WMT19(split=config.split)
    resolved = policy(config.filter)

    with gpu_monitor(
        config.reports_dir,
        config.filter.value,
        config.gpu_sample_interval,
    ) as gpu:
        produced = produce(resolved, resource, config)

    summary: dict[str, Any] = {
        "config": config_payload(config, resource),
        "final": {
            "selected_samples": produced.selected_samples,
            "total_samples": produced.statuses[-1][1].total_samples,
        },
        "gpu": gpu.summary(),
        "policy": config.filter.value,
        "stages": {key: status_payload(status) for key, status in produced.statuses},
    }
    if config.audit_samples_per_label > 0:
        summary["audit"] = audit(
            produced.decisions[-1],
            resource._dataset_factory(),
            config.reports_dir,
            samples_per_label=config.audit_samples_per_label,
        )
    path = config.reports_dir / "summary.json"
    path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def produce(resolved: Policy, resource: wmt19.WMT19, config: Config) -> Production:
    """Complete every policy stage, then open the committed intersection."""

    dataset_factory = resource._dataset_factory()
    input_id = resource.spec.id
    runtimes = {
        stage.key: _stage_runtime(stage, config)
        for stage in resolved.stages
    }
    decisions = resolved.decisions(
        dataset_factory=dataset_factory,
        input_id=input_id,
        max_new_samples=wmt19.DEFAULT_DECISION_SAMPLES,
        factories={key: runtime.factory for key, runtime in runtimes.items()},
    )
    statuses = tuple(
        (
            stage.key,
            complete_stage(
                stage,
                decision,
                config,
                devices=runtimes[stage.key].devices,
            ),
        )
        for stage, decision in zip(resolved.stages, decisions, strict=True)
    )
    selected = resolved.pipeline.open(
        dataset_factory=dataset_factory,
        input_id=input_id,
        max_new_samples=wmt19.DEFAULT_DECISION_SAMPLES,
    )
    try:
        selected_samples = len(selected)
    finally:
        close(selected)
    return Production(
        decisions=decisions,
        statuses=statuses,
        selected_samples=selected_samples,
    )


def complete_stage(
    stage: Stage,
    decisions: DecisionView,
    config: Config,
    *,
    devices: tuple[str, ...],
) -> DecisionStatus:
    """Publish missing windows for one stage with its operational profile."""

    status = decisions.status()
    while status.completed_samples < status.total_samples:
        completed = status.completed_samples
        status = produce_window(stage, decisions, config, devices=devices)
        if (
            status.completed_samples < status.total_samples
            and status.completed_samples <= completed
        ):
            raise RuntimeError(f"WMT19 filter stage {stage.key!r} made no progress.")
    return status


def produce_window(
    stage: Stage,
    decisions: DecisionView,
    config: Config,
    *,
    devices: tuple[str, ...],
) -> DecisionStatus:
    if stage.execution is Execution.LIGHTWEIGHT:
        batch_size = 1024
        num_workers = 0
        prefetch_factor = None
    else:
        batch_size = config.batch_size
        num_workers = config.num_workers
        prefetch_factor = config.read_prefetch
    return decisions.produce(
        device=devices,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        commit_samples=config.commit_samples,
        max_shard_samples=config.max_shard_samples,
        write_workers=config.write_workers,
        write_prefetch=config.write_prefetch,
    )


def _stage_runtime(stage: Stage, config: Config) -> StageRuntime:
    requested: str | tuple[str, ...]
    if stage.execution is Execution.LIGHTWEIGHT:
        requested = tuple("cpu" for _index in range(config.light_processes))
    else:
        requested = config.devices
    resolved = _runtime.resolve(
        stage.runtime_entry(),
        requested,
        overrides=FILTER_OVERRIDES,
    )
    return StageRuntime(
        devices=resolved.devices,
        factory=resolved.implementations[0],
    )


def status_payload(status: DecisionStatus) -> dict[str, Any]:
    return {
        "completed_samples": status.completed_samples,
        "counts": dict(status.counts),
        "total_samples": status.total_samples,
    }


def config_payload(config: Config, resource: wmt19.WMT19) -> dict[str, Any]:
    return {
        "audit_samples_per_label": config.audit_samples_per_label,
        "batch_size": config.batch_size,
        "commit_samples": config.commit_samples,
        "dataset_revision": resource.revision,
        "devices": (config.devices if isinstance(config.devices, str) else list(config.devices)),
        "filter": config.filter.value,
        "gpu_sample_interval": config.gpu_sample_interval,
        "input_id": resource.spec.id,
        "light_processes": config.light_processes,
        "max_new_samples": wmt19.DEFAULT_DECISION_SAMPLES,
        "max_shard_samples": config.max_shard_samples,
        "num_workers": config.num_workers,
        "read_prefetch": config.read_prefetch,
        "reports_dir": str(config.reports_dir),
        "split": config.split,
        "write_prefetch": config.write_prefetch,
        "write_workers": config.write_workers,
    }


def config_from_args(args: argparse.Namespace) -> Config:
    raw_devices = args.devices.strip()
    devices: str | tuple[str, ...]
    if raw_devices == "auto":
        devices = "auto"
    else:
        devices = tuple(item.strip() for item in raw_devices.split(",") if item.strip())
    if not devices:
        raise ValueError("devices must contain at least one device.")
    if args.audit_samples_per_label > 0 and args.filter is not wmt19.Filter.MODEL_V2:
        raise ValueError("bicleaner sample audit is only defined for model_v2.")
    reports_dir = (
        args.reports_dir
        if args.reports_dir is not None
        else dynamic_home() / "debug" / "wmt19" / args.filter.value / split_name(args.split)
    )
    return Config(
        split=args.split,
        filter=args.filter,
        reports_dir=reports_dir,
        light_processes=args.light_processes,
        batch_size=args.batch_size,
        devices=devices,
        num_workers=args.num_workers,
        read_prefetch=args.read_prefetch,
        commit_samples=args.commit_samples,
        max_shard_samples=args.max_shard_samples,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
        gpu_sample_interval=args.gpu_sample_interval,
        audit_samples_per_label=args.audit_samples_per_label,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Produce one complete published WMT19 zh-en filter policy."
    )
    parser.add_argument("--split", default=wmt19.DEFAULT_SPLIT)
    parser.add_argument(
        "--filter",
        type=wmt19.Filter,
        choices=tuple(wmt19.Filter),
        default=wmt19.Filter.MODEL_V1,
    )
    parser.add_argument("--reports-dir", type=Path)
    parser.add_argument("--light-processes", type=positive_int, default=32)
    parser.add_argument("--batch-size", type=positive_int, default=64)
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--num-workers", type=non_negative_int, default=0)
    parser.add_argument("--read-prefetch", type=positive_int)
    parser.add_argument("--commit-samples", type=positive_int, default=4096)
    parser.add_argument("--max-shard-samples", type=positive_int, default=250_000)
    parser.add_argument("--write-workers", type=non_negative_int, default=4)
    parser.add_argument("--write-prefetch", type=positive_int, default=8)
    parser.add_argument("--gpu-sample-interval", type=non_negative_float, default=2.0)
    parser.add_argument("--audit-samples-per-label", type=non_negative_int, default=0)
    return parser.parse_args(argv)


@dataclass
class ScoreStats:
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
            "histogram": self.histogram,
            "histogram_width": 1.0 / len(self.histogram),
            "max": self.maximum,
            "mean": None if self.count == 0 else self.total / self.count,
            "min": self.minimum,
            "missing": self.missing,
        }


def audit(
    decisions: DecisionView,
    dataset_factory: Callable[[], MapStyleABC],
    reports_dir: Path,
    *,
    samples_per_label: int,
) -> dict[str, Any]:
    randomizer = random.Random(0)
    seen: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    flag_counts: Counter[str] = Counter()
    label_flag_counts: dict[str, Counter[str]] = {}
    score_stats: dict[str, ScoreStats] = {}
    selected: dict[str, list[dict[str, Any]]] = {}
    for record in decisions.iter_metrics():
        label = record.label
        metrics = dict(record.metrics)
        seen[label] += 1
        label_counts[label] += 1
        score_stats.setdefault(label, ScoreStats()).add(metrics.get("bicleaner_score"))
        flags = metric_flags(metrics)
        flag_counts.update(flags)
        label_flag_counts.setdefault(label, Counter()).update(flags)
        candidate = {
            "label": label,
            "metrics": metrics,
            "sample_id": record.sample_id,
        }
        reservoir = selected.setdefault(label, [])
        if len(reservoir) < samples_per_label:
            reservoir.append(candidate)
            continue
        replacement = randomizer.randrange(seen[label])
        if replacement < samples_per_label:
            reservoir[replacement] = candidate

    candidates = sorted(
        (sample for rows in selected.values() for sample in rows),
        key=lambda row: (str(row["label"]), str(row["sample_id"])),
    )
    samples = sample_rows(dataset_factory, candidates)
    audit_path = reports_dir / "sample_audit.jsonl"
    audit_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in samples),
        encoding="utf-8",
    )
    return {
        "flag_counts": dict(flag_counts.most_common()),
        "label_counts": dict(label_counts),
        "label_flag_counts": {
            label: dict(counts.most_common()) for label, counts in label_flag_counts.items()
        },
        "sample_audit_path": str(audit_path),
        "samples_per_label": samples_per_label,
        "scores": {label: stats.summary() for label, stats in score_stats.items()},
    }


def sample_rows(
    dataset_factory: Callable[[], MapStyleABC],
    candidates: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    pending = {str(candidate["sample_id"]): candidate for candidate in candidates}
    samples: list[dict[str, Any]] = []
    dataset = dataset_factory()
    try:
        if not isinstance(dataset, SampleIdentity):
            raise TypeError("WMT19 audit source must provide sample_id().")
        for index in range(len(dataset)):
            sample_id = dataset.sample_id(index)
            candidate = pending.pop(sample_id, None)
            if candidate is None:
                continue
            sample = dataset[index]
            samples.append(
                {
                    **candidate,
                    "source": sample_text(sample, Role.SOURCE),
                    "target": sample_text(sample, Role.TARGET),
                }
            )
            if not pending:
                break
    finally:
        close(dataset)
    if pending:
        raise ValueError("WMT19 audit metrics contain unknown sample_id values.")
    return sorted(samples, key=lambda row: (str(row["label"]), str(row["sample_id"])))


def metric_flags(metrics: Mapping[str, object]) -> list[str]:
    flags = metrics.get("flags", [])
    if not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags):
        raise TypeError("filter metric flags must be a list of strings.")
    return flags


def sample_text(sample: Sample, role: Role) -> str:
    item = sample.get((role, Modality.TEXT))
    if not isinstance(item, TextItem):
        return ""
    value = item.views.get(TextView.TEXT)
    return value if isinstance(value, str) else ""


def split_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def close(value: object) -> None:
    closer = getattr(value, "close", None)
    if callable(closer):
        closer()


if __name__ == "__main__":
    main()
