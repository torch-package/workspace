"""Audit model-v2-selected WMT19 translation speech with ASR and MOS metrics.

The workflow reconstructs the same provider-specific waveform resource used by
speech production and tokenizer jobs. The selected input first applies the
WMT19 model-v2 translation decisions, then the published Whisper/UTMOS speech
rule evaluates both waveform roles.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import islice
from math import ceil, isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

from anydataset.filter import DecisionRecord, DecisionStatus
from anydataset.runtime import Devices, resolve_devices

from scripts._argparse import (
    non_negative_int,
    optional_positive_int,
    positive_float,
    positive_int,
)
from scripts._io import write_json
from scripts._materialization import FollowOptions, status_value
from scripts.wmt19._workspace import speech_quality_report_contract
from scripts.wmt19.translation_speech import (
    TranslationSpeechConfig,
    add_translation_speech_arguments,
    resource_id,
    resource_value,
    translation_speech_config,
)
from zhuyin.datasets.speech_quality import SpeechQualityProfile
from zhuyin.datasets.wmt19.translation import DIRECTIONS, WMT19TranslationDirection
from zhuyin.env import context, dynamic_home

if TYPE_CHECKING:
    from zhuyin.datasets.wmt19.translation_speech import (
        SpeechQualityDecisions,
        WMT19TranslationSpeech,
    )

DEFAULT_SAMPLES = 1_000
DEFAULT_BATCH_SIZE = 16
DEFAULT_NUM_WORKERS = 1
DEFAULT_COMMIT_SAMPLES = 64
DEFAULT_MAX_SHARD_SAMPLES = 1_000
QUALITY_PROFILE = SpeechQualityProfile.GENERATED

_BRANCHES = tuple(item.branch_id for item in DIRECTIONS)


@dataclass(frozen=True)
class AuditResourceConfig:
    """Provider-specific audit inputs shared by all commands."""

    resources: tuple[TranslationSpeechConfig, ...]

    def __post_init__(self) -> None:
        branches = self.branches
        if not branches or any(branch not in _BRANCHES for branch in branches):
            raise ValueError("audit branches must contain supported WMT19 branch ids.")
        if len(set(branches)) != len(branches):
            raise ValueError("audit branches must be unique.")

    @property
    def branches(self) -> tuple[str, ...]:
        return tuple(resource.branch for resource in self.resources)

    def factories(self) -> dict[str, SpeechDatasetFactory]:
        return {resource.branch: SpeechDatasetFactory(resource) for resource in self.resources}


@dataclass(frozen=True)
class StatusConfig:
    """Read-only four-layer coverage inspection."""

    resource: AuditResourceConfig
    samples: int = DEFAULT_SAMPLES
    command: Literal["status"] = "status"

    def __post_init__(self) -> None:
        if self.samples <= 0:
            raise ValueError("speech audit samples must be positive.")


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
    samples: int = DEFAULT_SAMPLES
    command: Literal["audit"] = "audit"

    def __post_init__(self) -> None:
        if self.samples <= 0:
            raise ValueError("speech audit samples must be positive.")


@dataclass(frozen=True)
class FollowConfig:
    """Long-lived audit producer over a growing waveform universe."""

    resource: AuditResourceConfig
    options: AuditOptions
    follow: FollowOptions = FollowOptions()
    command: Literal["follow"] = "follow"


Config = StatusConfig | AuditConfig | FollowConfig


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
    if isinstance(config, AuditConfig):
        return audit(config)
    return follow(config)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser("status", help="inspect durable audit coverage")
    _resource_arguments(status_parser)
    status_parser.add_argument("--samples", type=positive_int, default=DEFAULT_SAMPLES)

    audit_parser = subparsers.add_parser("audit", help="ensure and report a decision prefix")
    _resource_arguments(audit_parser)
    audit_parser.add_argument("--samples", type=positive_int, default=DEFAULT_SAMPLES)
    _execution_arguments(audit_parser)

    follow_parser = subparsers.add_parser(
        "follow",
        help="follow newly committed waveform samples",
    )
    add_translation_speech_arguments(
        follow_parser,
        branch_choices=_BRANCHES,
    )
    _execution_arguments(follow_parser)
    follow_parser.add_argument("--max-new-samples", type=positive_int)
    follow_parser.add_argument("--once", action="store_true")
    follow_parser.add_argument("--poll-interval", type=positive_float, default=30.0)
    follow_parser.add_argument("--recent-events", type=positive_int, default=16)

    args = parser.parse_args(argv)
    if args.command in {"audit", "follow"} and not _valid_device(args.device):
        parser.error(f"{args.command} --device must be auto, cpu, or cuda:<index>")
    if args.translation_root is not None and args.translation_root == args.translation_staging_dir:
        parser.error("translation-root and translation-staging-dir must be distinct")
    return args


def _execution_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=positive_int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--num-workers",
        type=non_negative_int,
        default=DEFAULT_NUM_WORKERS,
    )
    parser.add_argument("--prefetch-factor", type=optional_positive_int)
    parser.add_argument(
        "--commit-samples",
        type=positive_int,
        default=DEFAULT_COMMIT_SAMPLES,
    )
    parser.add_argument(
        "--max-shard-samples",
        type=positive_int,
        default=DEFAULT_MAX_SHARD_SAMPLES,
    )
    parser.add_argument("--write-workers", type=non_negative_int, default=1)
    parser.add_argument("--write-prefetch", type=optional_positive_int)
    parser.add_argument("--reports-dir", type=Path)


def _resource_arguments(parser: argparse.ArgumentParser) -> None:
    add_translation_speech_arguments(
        parser,
        branch_choices=(*_BRANCHES, "both"),
        branch_required=False,
        branch_default="both",
    )


def config_from_args(args: argparse.Namespace) -> Config:
    template = translation_speech_config(args)
    resource = AuditResourceConfig(
        resources=tuple(
            replace(template, branch=branch) for branch in _selected_branches(args.branch)
        ),
    )
    if args.command == "status":
        return StatusConfig(resource, args.samples)
    options = AuditOptions(
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=(None if args.num_workers == 0 else args.prefetch_factor),
        commit_samples=args.commit_samples,
        max_shard_samples=args.max_shard_samples,
        write_workers=args.write_workers,
        write_prefetch=(None if args.write_workers == 0 else args.write_prefetch),
        reports_dir=args.reports_dir,
    )
    if args.command == "audit":
        return AuditConfig(resource, options, args.samples)
    return FollowConfig(
        resource,
        options,
        FollowOptions(
            max_new_samples=args.max_new_samples,
            once=args.once,
            poll_interval=args.poll_interval,
            recent_events=args.recent_events,
        ),
    )


@dataclass(frozen=True)
class SpeechDatasetFactory:
    """Bind one provider-specific waveform universe."""

    resource: TranslationSpeechConfig

    def __post_init__(self) -> None:
        if self.resource.branch not in _BRANCHES:
            raise ValueError(f"unsupported translation speech branch: {self.resource.branch!r}")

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

    return {"branches": _status(config.resource.factories(), samples=config.samples)}


def _status(
    factories: Mapping[str, SpeechDatasetFactory],
    *,
    samples: int,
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
                "requested_samples": samples,
                "ready": audit_status.total_samples >= samples,
            },
            "audit": {
                **_budget_status(audit_status, samples),
                "input_id": factory.input_id,
            },
        }
    return report


def audit(config: AuditConfig) -> dict[str, object]:
    factories = config.resource.factories()
    options = config.options
    quality = speech_quality_report_contract(QUALITY_PROFILE)
    root = options.reports_dir or dynamic_home() / "debug" / "wmt19-translation-speech-audit-v1"
    devices = resolve_devices(options.device)
    report: dict[str, object] = {}
    for branch, factory in factories.items():
        speech = factory.speech()
        speech_resource = resource_value(factory.resource, speech)
        report_root = root / resource_id(factory.resource, speech)
        requested_samples = config.samples
        decisions = _audit_decisions(factory)
        before = decisions.status()
        if before.total_samples < requested_samples:
            raise RuntimeError(
                f"speech audit requested {requested_samples} samples, but only "
                f"{before.total_samples} are available."
            )
        while before.completed_samples < requested_samples:
            after = _produce(decisions, devices=devices, options=options)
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
        resource_ids[0] if len(resource_ids) == 1 else "resources-" + _resource_set_id(resource_ids)
    )
    path = summary_dir / "summary.json"
    write_json(path, output)
    return {**output, "summary_path": str(path)}


def follow(
    config: FollowConfig,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, object]:
    """Continuously publish decisions for each newly committed waveform segment."""

    factories = config.resource.factories()
    options = config.options
    policy = config.follow
    quality = speech_quality_report_contract(QUALITY_PROFILE)
    devices = resolve_devices(options.device)
    decisions = {branch: _audit_decisions(factory) for branch, factory in factories.items()}
    recent: deque[Mapping[str, object]] = deque(maxlen=policy.recent_events)
    started = clock()
    iterations = 0
    published_samples = 0
    final_speech: dict[str, object] = {}
    final_decisions: dict[str, DecisionStatus] = {}

    while True:
        iterations += 1
        made_progress = False
        all_sealed = True
        source_grew_during_iteration = False
        for branch, factory in factories.items():
            view = decisions[branch]
            before = view.status()
            _validate_decision_status(before, branch=branch)
            remaining = (
                None
                if policy.max_new_samples is None
                else max(policy.max_new_samples - published_samples, 0)
            )
            if before.completed_samples < before.total_samples and remaining != 0:
                after = _produce(view, devices=devices, options=options)
                _validate_decision_status(after, branch=branch)
                if after.completed_samples <= before.completed_samples:
                    raise RuntimeError(
                        f"speech audit follower for {branch!r} made no progress: "
                        f"completed_samples stayed at {before.completed_samples}."
                    )
                delta = after.completed_samples - before.completed_samples
                published_samples += delta
                made_progress = True
            else:
                after = before

            speech_status = factory.speech().status()
            caught_up = (
                after.completed_samples == after.total_samples
                and after.total_samples == speech_status.completed_samples
            )
            sealed = speech_status.sealed and caught_up
            all_sealed = all_sealed and sealed
            source_grew_during_iteration = (
                source_grew_during_iteration
                or speech_status.completed_samples > before.total_samples
            )
            final_speech[branch] = status_value(speech_status)
            final_decisions[branch] = after
            event = {
                "branch": branch,
                "iteration": iterations,
                "speech": status_value(speech_status),
                "before": _decision_status_value(before),
                "after": _decision_status_value(after),
                "published_samples": after.completed_samples - before.completed_samples,
                "caught_up": caught_up,
                "sealed": sealed,
            }
            recent.append(event)
            _event(event)

        budget_exhausted = (
            policy.max_new_samples is not None and published_samples >= policy.max_new_samples
        )
        if all_sealed or policy.once or budget_exhausted:
            break
        if not made_progress and not source_grew_during_iteration:
            sleep(policy.poll_interval)

    branch_reports: dict[str, object] = {}
    for branch, factory in factories.items():
        view = decisions[branch]
        decision_status = final_decisions[branch]
        summary = _summary(view, max_samples=decision_status.completed_samples)
        summary.update(
            {
                "audit": _decision_status_value(decision_status),
                "input_id": factory.input_id,
                "speech": resource_value(factory.resource, factory.speech()),
                "speech_status": final_speech[branch],
            }
        )
        branch_reports[branch] = summary

    output: dict[str, object] = {
        "branches": branch_reports,
        "evaluator": quality.evaluator,
        "evaluator_identity": quality.evaluator_identity,
        "profile": quality.profile,
        "rule": quality.rule,
        "elapsed_seconds": clock() - started,
        "iterations": iterations,
        "published_samples": published_samples,
        "recent_events": list(recent),
        "execution": {
            "batch_size": options.batch_size,
            "commit_samples": options.commit_samples,
            "max_new_samples": policy.max_new_samples,
            "max_shard_samples": options.max_shard_samples,
            "num_workers": options.num_workers,
            "poll_interval": policy.poll_interval,
            "write_workers": options.write_workers,
        },
    }
    root = options.reports_dir or dynamic_home() / "debug" / "wmt19-translation-speech-audit-v1"
    resource_ids = sorted(
        resource_id(factory.resource, factory.speech()) for factory in factories.values()
    )
    summary_dir = root / (
        resource_ids[0] if len(resource_ids) == 1 else "resources-" + _resource_set_id(resource_ids)
    )
    path = summary_dir / "follow-summary.json"
    write_json(path, output)
    return {**output, "summary_path": str(path)}


class _DecisionProducer(Protocol):
    def produce(
        self,
        *,
        device: Devices,
        batch_size: int,
        num_workers: int,
        prefetch_factor: int | None,
        commit_samples: int,
        max_shard_samples: int | None,
        write_workers: int,
        write_prefetch: int | None,
    ) -> DecisionStatus: ...


def _produce(
    decisions: _DecisionProducer,
    *,
    devices: Devices,
    options: AuditOptions,
) -> DecisionStatus:
    return decisions.produce(
        device=devices,
        batch_size=options.batch_size,
        num_workers=options.num_workers,
        prefetch_factor=options.prefetch_factor,
        commit_samples=options.commit_samples,
        max_shard_samples=options.max_shard_samples,
        write_workers=options.write_workers,
        write_prefetch=options.write_prefetch,
    )


def _validate_decision_status(status: DecisionStatus, *, branch: str) -> None:
    if status.completed_samples > status.total_samples:
        raise RuntimeError(
            f"speech audit coverage for {branch!r} exceeds its visible waveform universe: "
            f"{status.completed_samples} > {status.total_samples}."
        )


def _decision_status_value(status: DecisionStatus) -> dict[str, object]:
    return {
        "available_samples": status.total_samples,
        "completed_samples": status.completed_samples,
        "counts": dict(status.counts),
    }


def _event(value: Mapping[str, object]) -> None:
    print(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )


def _resource_set_id(values: Sequence[str]) -> str:
    import hashlib

    payload = json.dumps(list(values), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _audit_decisions(
    factory: SpeechDatasetFactory,
) -> SpeechQualityDecisions:
    return factory.speech().quality_decisions(QUALITY_PROFILE)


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
