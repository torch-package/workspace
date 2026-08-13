"""Audit model-v2-selected WMT19 translation speech with ASR and MOS metrics.

The workflow reads the explicit cycle-speaker v1 Qwen speech lineage that was
materialized by the former default translation-speech entrance. It does not
add fallback behavior to the current random-speaker v2 public loader. The
selected input first applies the WMT19 model-v2 translation decisions, then a
pinned Whisper/UTMOS speech rule evaluates both waveform roles.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from math import ceil, isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

from anydataset import FilterRule
from anydataset.dataset import DatasetUniverse, MapStyleABC
from anydataset.filter import DecisionRecord, DecisionStatus, DecisionView, FilterFactory
from anydataset.runtime import resolve_devices

from scripts._argparse import non_negative_int, optional_positive_int, positive_int
from scripts._io import write_json
from scripts._materialization import status_value
from zhuyin.datasets.wmt19 import translations, wmt19
from zhuyin.datasets.wmt19._direction import DIRECTIONS
from zhuyin.datasets.wmt19._direction import branch as direction
from zhuyin.datasets.wmt19._filter_policy import Stage, policy
from zhuyin.datasets.wmt19._translation_speech_quality import (
    SPEECH_DECISION_SAMPLES,
    SPEECH_FILTER_LABELS,
    SPEECH_FILTER_METRICS,
    SPEECH_FILTER_NAME,
    SPEECH_FILTER_RULE_ID,
    SPEECH_FILTER_VERSION,
    SpeechQualityFactory,
    evaluator_identity,
    evaluator_payload,
    profile_payload,
    rule_payload,
    speech_quality_rule,
)
from zhuyin.datasets.wmt19._translation_speech_quality import (
    decision_input_id as speech_quality_input_id,
)
from zhuyin.datasets.wmt19.translation import (
    DEFAULT_FRAGMENT_SAMPLES as TRANSLATION_DECISION_SAMPLES,
)
from zhuyin.datasets.wmt19.translation import WMT19TranslationDirection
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
    """Logical cycle-v1 audit input shared by status and execution."""

    branches: tuple[str, ...]
    translation_root: Path | None = None
    translation_staging_dir: Path | None = None
    speech_root: Path | None = None
    split: str = wmt19.DEFAULT_SPLIT
    samples: int = DEFAULT_SAMPLES

    def __post_init__(self) -> None:
        if not self.branches or any(branch not in _BRANCHES for branch in self.branches):
            raise ValueError("audit branches must contain supported WMT19 branch ids.")
        if len(set(self.branches)) != len(self.branches):
            raise ValueError("audit branches must be unique.")
        if self.samples <= 0:
            raise ValueError("audit samples must be positive.")

    def factories(self) -> dict[str, SpeechDatasetFactory]:
        return {
            branch: SpeechDatasetFactory(
                branch=branch,
                translation_root=self.translation_root,
                translation_staging_dir=self.translation_staging_dir,
                speech_root=self.speech_root,
                split=self.split,
                samples=self.samples,
            )
            for branch in self.branches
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
    parser.add_argument("--branch", choices=(*_BRANCHES, "both"), default="both")
    parser.add_argument("--translation-root", type=Path)
    parser.add_argument("--translation-staging-dir", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", default=wmt19.DEFAULT_SPLIT)
    parser.add_argument("--samples", type=positive_int, default=DEFAULT_SAMPLES)


def config_from_args(args: argparse.Namespace) -> Config:
    resource = AuditResourceConfig(
        branches=_selected_branches(args.branch),
        translation_root=args.translation_root,
        translation_staging_dir=args.translation_staging_dir,
        speech_root=args.root,
        split=args.split,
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
    """Bind the complete waveform universe and expose a bounded audit budget."""

    branch: str
    translation_root: Path | None
    translation_staging_dir: Path | None
    speech_root: Path | None
    split: str
    samples: int

    def __post_init__(self) -> None:
        if self.branch not in _BRANCHES:
            raise ValueError(f"unsupported translation speech branch: {self.branch!r}")
        if self.samples <= 0:
            raise ValueError("speech audit samples must be positive")

    def __call__(self) -> MapStyleABC:
        """Open the complete model-v2-selected waveform universe.

        ``samples`` is a decision-prefix target, not a dataset-boundary
        restriction. Keeping the factory identity and universe independent of
        that target lets stable production windows append to the same cache and
        permits downstream readers to apply the quality selection without
        changing the physical waveform input.
        """

        return self.open_selected()

    def open_selected(self) -> MapStyleABC:
        """Open the complete model-v2-selected speech prefix visible now."""

        source = self.source()
        decisions = _translation_decisions(source).open()
        speech = source.synthesize(
            "qwen",
            root=self.speech_root,
            qwen_lineage="cycle_v1",
        ).load()
        try:
            selected = decisions.project(DatasetUniverse(speech))
            decisions = None
            speech = None
            return selected
        finally:
            _close(decisions)
            _close(speech)

    def source(self) -> WMT19TranslationDirection:
        """Return the public unfiltered translation branch."""

        selected = direction(self.branch)
        return translations(
            root=self.translation_root,
            staging_dir=self.translation_staging_dir,
            split=self.split,
            filter=None,
        ).direction(
            source=selected.source_language,
            target=selected.target_language,
        )

    def speech(self) -> WMT19TranslationSpeech:
        """Return the public cycle-v1 waveform resource without opening it."""

        return self.source().synthesize(
            "qwen",
            root=self.speech_root,
            qwen_lineage="cycle_v1",
        )

    @property
    def input_id(self) -> str:
        speech = self.speech()
        stage = _translation_stage()
        return speech_quality_input_id(
            branch=self.branch,
            speech_input_id=speech.input_id,
            translation_filter={
                "content_id": stage.rule.content_id,
                "labels": stage.labels,
                "metrics": stage.metrics,
                "rule_id": stage.rule.rule_id,
                "version": stage.rule.version,
            },
        )


@dataclass(frozen=True)
class _TranslationBranchFactory:
    source: WMT19TranslationDirection

    def __call__(self) -> MapStyleABC:
        return self.source.load()


def _translation_stage() -> Stage:
    resolved = policy(wmt19.Filter.MODEL_V2)
    if len(resolved.stages) != 1:
        raise RuntimeError(
            "translation speech audit requires a single-stage model-v2 policy until "
            "a shared multi-stage watermark contract is available."
        )
    return resolved.stages[0]


def _translation_decisions(source: WMT19TranslationDirection) -> DecisionView:
    return _translation_stage().bind(
        dataset_factory=_TranslationBranchFactory(source),
        input_id=source.input_id,
        max_new_samples=TRANSLATION_DECISION_SAMPLES,
    )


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
        translation_decisions = _translation_decisions(source).status()
        selected = factory.open_selected()
        try:
            available = len(selected)
            audit_status = _audit_decisions(factory).status()
            report[branch] = {
                "translation": status_value(translation),
                "speech": status_value(speech_status),
                "selection": {
                    "available_samples": available,
                    "requested_samples": factory.samples,
                    "ready": available >= factory.samples,
                    "translation_decisions": _decision_status(translation_decisions),
                },
                "audit": {
                    **_budget_status(audit_status, factory.samples),
                    "input_id": factory.input_id,
                },
            }
        finally:
            _close(selected)
    return report


def audit(config: AuditConfig) -> dict[str, object]:
    factories = config.resource.factories()
    options = config.options
    root = options.reports_dir or dynamic_home() / "debug" / "wmt19-translation-speech-audit-v1"
    devices = resolve_devices(options.device)
    quality_factory = SpeechQualityFactory()
    report: dict[str, object] = {}
    for branch, factory in factories.items():
        requested_samples = getattr(factory, "samples", SPEECH_DECISION_SAMPLES)
        decisions = _audit_decisions(factory, quality_factory=quality_factory)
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
                    "evaluator_identity": evaluator_identity(),
                    "evaluator": evaluator_payload(),
                }
            )
            report[branch] = summary
            branch_path = root / f"{branch}.json"
            write_json(branch_path, summary)
        finally:
            _close(result)
    output = {
        "branches": report,
        "evaluator": evaluator_payload(),
        "evaluator_identity": evaluator_identity(),
        "profile": profile_payload(),
        "rule": rule_payload(),
    }
    path = root / "summary.json"
    write_json(path, output)
    return {**output, "summary_path": str(path)}


def _audit_decisions(
    factory: SpeechDatasetFactory,
    *,
    quality_factory: FilterFactory | None = None,
) -> DecisionView:
    return speech_quality_rule(quality_factory).bind(
        dataset_factory=factory.open_selected,
        labels=SPEECH_FILTER_LABELS,
        input_id=factory.input_id,
        metrics=SPEECH_FILTER_METRICS,
        max_new_samples=SPEECH_DECISION_SAMPLES,
    )


def speech_filter_rule(factory: FilterFactory | None = None) -> FilterRule:
    """Compatibility alias for the shared published speech-quality rule."""

    return speech_quality_rule(factory)


def _decision_status(status: DecisionStatus) -> dict[str, object]:
    return {
        "completed_samples": status.completed_samples,
        "expected_samples": status.total_samples,
        "complete": status.completed_samples == status.total_samples,
        "counts": dict(status.counts),
    }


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


__all__ = [
    "SPEECH_FILTER_NAME",
    "SPEECH_FILTER_RULE_ID",
    "SPEECH_FILTER_VERSION",
    "SpeechDatasetFactory",
    "SpeechQualityFactory",
    "speech_filter_rule",
]
