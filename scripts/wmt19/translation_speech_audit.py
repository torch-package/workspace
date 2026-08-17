"""Audit model-v2-selected WMT19 translation speech with ASR and MOS metrics.

The workflow reconstructs the same provider-specific waveform resource used by
speech production and tokenizer jobs. The selected input first applies the
WMT19 model-v2 translation decisions, then the published Whisper/UTMOS speech
rule evaluates both waveform roles.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import islice
from math import ceil, isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

from anydataset.filter import DecisionRecord, DecisionStatus, DecisionView
from anydataset.runtime import resolve_devices

from scripts._argparse import non_negative_int, optional_positive_int, positive_int
from scripts._io import write_json
from scripts._materialization import status_value
from scripts.wmt19._workspace import speech_quality_report_contract
from scripts.wmt19.translation_speech import (
    TranslationSpeechConfig,
    add_translation_speech_arguments,
    resource_id,
    resource_value,
    translation_speech_config,
)
from zhuyin.datasets.wmt19 import wmt19
from zhuyin.datasets.wmt19.translation import DIRECTIONS, WMT19TranslationDirection
from zhuyin.env import context, dynamic_home

if TYPE_CHECKING:
    from zhuyin.datasets.wmt19.translation_speech import WMT19TranslationSpeech

DEFAULT_SAMPLES = 1_000
DEFAULT_BATCH_SIZE = 16
DEFAULT_NUM_WORKERS = 1
DEFAULT_COMMIT_SAMPLES = 64
DEFAULT_MAX_SHARD_SAMPLES = 1_000

_BRANCHES = tuple(item.branch_id for item in DIRECTIONS)


@dataclass(frozen=True)
class AuditResourceConfig:
    """Provider-specific audit inputs shared by status and execution."""

    resources: tuple[TranslationSpeechConfig, ...]
    samples: int = DEFAULT_SAMPLES

    def __post_init__(self) -> None:
        branches = self.branches
        if not branches or any(branch not in _BRANCHES for branch in branches):
            raise ValueError("audit branches must contain supported WMT19 branch ids.")
        if len(set(branches)) != len(branches):
            raise ValueError("audit branches must be unique.")
        if self.samples <= 0:
            raise ValueError("audit samples must be positive.")

    @property
    def branches(self) -> tuple[str, ...]:
        return tuple(resource.branch for resource in self.resources)

    def factories(self) -> dict[str, SpeechDatasetFactory]:
        return {
            resource.branch: SpeechDatasetFactory(resource, self.samples)
            for resource in self.resources
        }


@dataclass(frozen=True)
class StatusConfig:
    """Read-only four-layer coverage inspection."""

    resource: AuditResourceConfig
    command: Literal["status"] = "status"


@dataclass(frozen=True)
class AuditOptions:
    """Execution-only speech evaluation and report options."""

    device: str = "cpu"
    batch_size: int = DEFAULT_BATCH_SIZE
    num_workers: int = DEFAULT_NUM_WORKERS
    prefetch_factor: int | None = None
    commit_samples: int = DEFAULT_COMMIT_SAMPLES
    max_shard_samples: int = DEFAULT_MAX_SHARD_SAMPLES
    write_workers: int = 1
    write_prefetch: int | None = None
    reports_dir: Path | None = None


@dataclass(frozen=True)
class AuditConfig:
    """One executable prefix audit."""

    resource: AuditResourceConfig
    options: AuditOptions
    command: Literal["audit"] = "audit"


Config = StatusConfig | AuditConfig


def main(argv: Sequence[str] | None = None) -> int:
    config = config_from_args(parse_args(argv))
    with context():
        report = run(config)
    print(
        json.dumps(
            report,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def run(config: Config) -> dict[str, object]:
    if isinstance(config, StatusConfig):
        return status(config)
    return audit(config)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser("status", help="inspect durable audit coverage")
    _resource_arguments(status_parser)

    audit_parser = subparsers.add_parser("audit", help="ensure and report a decision prefix")
    _resource_arguments(audit_parser)
    audit_parser.add_argument("--device", default="cpu")
    audit_parser.add_argument("--batch-size", type=positive_int, default=DEFAULT_BATCH_SIZE)
    audit_parser.add_argument(
        "--num-workers",
        type=non_negative_int,
        default=DEFAULT_NUM_WORKERS,
    )
    audit_parser.add_argument("--prefetch-factor", type=optional_positive_int)
    audit_parser.add_argument(
        "--commit-samples",
        type=positive_int,
        default=DEFAULT_COMMIT_SAMPLES,
    )
    audit_parser.add_argument(
        "--max-shard-samples",
        type=positive_int,
        default=DEFAULT_MAX_SHARD_SAMPLES,
    )
    audit_parser.add_argument("--write-workers", type=non_negative_int, default=1)
    audit_parser.add_argument("--write-prefetch", type=optional_positive_int)
    audit_parser.add_argument("--reports-dir", type=Path)
    args = parser.parse_args(argv)
    if args.command == "audit" and not _valid_device(args.device):
        parser.error("audit --device must be auto, cpu, or cuda:<index>")
    if args.translation_root is not None and args.translation_root == args.translation_staging_dir:
        parser.error("translation-root and translation-staging-dir must be distinct")
    return args


def _resource_arguments(parser: argparse.ArgumentParser) -> None:
    add_translation_speech_arguments(
        parser,
        branch_choices=(*_BRANCHES, "both"),
        branch_required=False,
        branch_default="both",
    )
    parser.add_argument("--samples", type=positive_int, default=DEFAULT_SAMPLES)


def config_from_args(args: argparse.Namespace) -> Config:
    template = replace(
        translation_speech_config(args),
        translation_filter=wmt19.Filter.MODEL_V2,
    )
    resource = AuditResourceConfig(
        resources=tuple(
            replace(template, branch=branch) for branch in _selected_branches(args.branch)
        ),
        samples=args.samples,
    )
    if args.command == "status":
        return StatusConfig(resource)
    return AuditConfig(
        resource,
        AuditOptions(
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            prefetch_factor=(None if args.num_workers == 0 else args.prefetch_factor),
            commit_samples=args.commit_samples,
            max_shard_samples=args.max_shard_samples,
            write_workers=args.write_workers,
            write_prefetch=(None if args.write_workers == 0 else args.write_prefetch),
            reports_dir=args.reports_dir,
        ),
    )


@dataclass(frozen=True)
class SpeechDatasetFactory:
    """Bind one provider-specific waveform universe and audit budget."""

    resource: TranslationSpeechConfig
    samples: int

    def __post_init__(self) -> None:
        if self.resource.branch not in _BRANCHES:
            raise ValueError(
                f"unsupported translation speech branch: {self.resource.branch!r}"
            )
        if self.samples <= 0:
            raise ValueError("speech audit samples must be positive")

    @property
    def branch(self) -> str:
        return self.resource.branch

    def source(self) -> WMT19TranslationDirection:
        """Return the public unfiltered translation branch."""

        source, _speech = self.resource.resources()
        return source

    def speech(self) -> WMT19TranslationSpeech:
        """Return the configured waveform resource without opening it."""

        _source, speech = self.resource.resources()
        return speech

    @property
    def input_id(self) -> str:
        return self.speech().quality_input_id


def status(config: StatusConfig) -> dict[str, object]:
    """Inspect translation, speech, selected prefix, and audit cache coverage."""

    return {"branches": _status(config.resource.factories())}


def _status(
    factories: Mapping[str, SpeechDatasetFactory],
) -> dict[str, dict[str, object]]:
    report: dict[str, dict[str, object]] = {}
    for branch, factory in factories.items():
        source = factory.source()
        speech = factory.speech()
        translation = source.status()
        speech_status = speech.status()
        audit_status = _audit_decisions(factory).status()
        report[branch] = {
            "translation": status_value(translation),
            "speech": {
                **resource_value(factory.resource, speech),
                "status": status_value(speech_status),
            },
            "selection": {
                "available_samples": audit_status.total_samples,
                "requested_samples": factory.samples,
                "ready": audit_status.total_samples >= factory.samples,
            },
            "audit": {
                **_budget_status(audit_status, factory.samples),
                "input_id": factory.input_id,
            },
        }
    return report


def audit(config: AuditConfig) -> dict[str, object]:
    factories = config.resource.factories()
    options = config.options
    quality = speech_quality_report_contract()
    root = options.reports_dir or dynamic_home() / "debug" / "wmt19-translation-speech-audit-v1"
    devices = resolve_devices(options.device)
    report: dict[str, object] = {}
    for branch, factory in factories.items():
        speech = factory.speech()
        speech_resource = resource_value(factory.resource, speech)
        report_root = root / resource_id(factory.resource, speech)
        requested_samples = factory.samples
        decisions = _audit_decisions(factory)
        before = decisions.status()
        if before.total_samples < requested_samples:
            raise RuntimeError(
                f"speech audit requested {requested_samples} samples, but only "
                f"{before.total_samples} are available."
            )
        while before.completed_samples < requested_samples:
            after = decisions.produce(
                device=devices,
                batch_size=options.batch_size,
                num_workers=options.num_workers,
                prefetch_factor=options.prefetch_factor,
                commit_samples=options.commit_samples,
                max_shard_samples=options.max_shard_samples,
                write_workers=options.write_workers,
                write_prefetch=options.write_prefetch,
            )
            if after.completed_samples <= before.completed_samples:
                raise RuntimeError("speech audit decision production made no progress.")
            before = after
        result = decisions.open()
        try:
            summary = _summary(decisions, max_samples=requested_samples)
            summary.update(
                {
                    "completed_samples": before.completed_samples,
                    "input_id": factory.input_id,
                    "requested_samples": requested_samples,
                    "speech": speech_resource,
                    "evaluator_identity": quality.evaluator_identity,
                    "evaluator": quality.evaluator,
                }
            )
            report[branch] = summary
            branch_path = report_root / f"{branch}.json"
            write_json(branch_path, summary)
        finally:
            _close(result)
    output = {
        "branches": report,
        "evaluator": quality.evaluator,
        "evaluator_identity": quality.evaluator_identity,
        "profile": quality.profile,
        "rule": quality.rule,
    }
    resource_ids = sorted(
        resource_id(factory.resource, factory.speech()) for factory in factories.values()
    )
    summary_dir = root / (
        resource_ids[0]
        if len(resource_ids) == 1
        else "resources-" + _resource_set_id(resource_ids)
    )
    path = summary_dir / "summary.json"
    write_json(path, output)
    return {**output, "summary_path": str(path)}


def _resource_set_id(values: Sequence[str]) -> str:
    import hashlib

    payload = json.dumps(list(values), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _audit_decisions(
    factory: SpeechDatasetFactory,
) -> DecisionView:
    return factory.speech().quality_decisions()


def _budget_status(status: DecisionStatus, requested: int) -> dict[str, object]:
    return {
        "completed_samples": min(status.completed_samples, requested),
        "expected_samples": requested,
        "published_samples": status.completed_samples,
        "available_samples": status.total_samples,
        "complete": status.completed_samples >= requested,
        "counts": dict(status.counts),
    }


class _MetricsDataset(Protocol):
    def iter_metrics(self) -> Iterable[DecisionRecord]: ...


def _summary(
    dataset: _MetricsDataset,
    *,
    max_samples: int | None = None,
) -> dict[str, object]:
    labels: Counter[str] = Counter()
    flags: Counter[str] = Counter()
    role_metrics: dict[str, dict[str, list[float]]] = {}
    records = dataset.iter_metrics()
    for row in records if max_samples is None else islice(records, max_samples):
        label, metrics = row.label, row.metrics
        labels[label] += 1
        raw_flags = metrics.get("flags", [])
        if not isinstance(raw_flags, list):
            raise TypeError("speech filter flags must be a list of strings.")
        flag_values = cast(list[object], raw_flags)
        if not all(isinstance(value, str) for value in flag_values):
            raise TypeError("speech filter flags must be a list of strings.")
        flags.update(cast(list[str], flag_values))
        raw_items = metrics.get("items", [])
        if not isinstance(raw_items, list):
            raise TypeError("speech filter items must be a list.")
        for raw_item in cast(list[object], raw_items):
            item = _string_mapping(raw_item, "speech filter item metrics")
            role = item.get("role")
            if not isinstance(role, str) or not role:
                raise TypeError("speech filter item role must be a non-empty string.")
            metrics_by_name = role_metrics.setdefault(role, {})
            for name in ("utmos", "wer", "chrf", "bleu", "duration_seconds"):
                value = item.get(name)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(f"speech filter item {name} must be numeric.")
                numeric = float(value)
                if not isfinite(numeric):
                    raise ValueError(f"speech filter item {name} must be finite.")
                metrics_by_name.setdefault(name, []).append(numeric)
    return {
        "flag_counts": dict(flags.most_common()),
        "label_counts": dict(labels),
        "metrics": {
            role: {name: _numeric_summary(values) for name, values in metrics.items()}
            for role, metrics in role_metrics.items()
        },
    }


def _string_mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    mapping = cast(Mapping[object, object], value)
    if not all(isinstance(key, str) for key in mapping):
        raise TypeError(f"{name} keys must be strings.")
    return cast(Mapping[str, object], mapping)


def _numeric_summary(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    if any(not isfinite(value) for value in values):
        raise ValueError("numeric summary values must be finite.")
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
        "min": ordered[0],
        "p10": _quantile(ordered, 0.10),
        "p50": _quantile(ordered, 0.50),
        "p90": _quantile(ordered, 0.90),
    }


def _quantile(values: Sequence[float], fraction: float) -> float:
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("quantile fraction must be between zero and one.")
    # Nearest-rank quantiles use a one-based rank and never banker's rounding.
    rank = max(1, ceil(len(values) * fraction))
    return values[rank - 1]


def _selected_branches(value: str) -> tuple[str, ...]:
    return _BRANCHES if value == "both" else (value,)


def _close(value: object) -> None:
    close = getattr(value, "close", None)
    if callable(close):
        close()


def _valid_device(value: str) -> bool:
    if value in {"auto", "cpu"}:
        return True
    prefix = "cuda:"
    return value.startswith(prefix) and value.removeprefix(prefix).isdecimal()


if __name__ == "__main__":
    raise SystemExit(main())
