"""Audit model-v2-selected WMT19 translation speech with ASR and MOS metrics.

The workflow reads the explicit cycle-speaker v1 Qwen speech lineage that was
materialized by the former default translation-speech entrance. It does not
add fallback behavior to the current random-speaker v2 public loader. The
selected input first applies the WMT19 model-v2 translation decisions, then a
pinned Whisper/UTMOS speech rule evaluates both waveform roles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

from anydataset import FilterRule
from anydataset.dataset import DatasetUniverse, MapStyleABC, OrderedIndexView
from anydataset.filter import DecisionRecord, DecisionStatus, DecisionView, FilterFactory
from anydataset.quality.rules import QualityLabel
from anydataset.quality.speech import SpeechQuality, SpeechQualityProfile
from anytrain.evaluator.speech import (
    SpeechEvaluatorConfig,
    SpeechEvaluatorLoadOptions,
    UTMOSLoadOptions,
    WhisperLoadOptions,
)

from scripts._argparse import non_negative_int, optional_positive_int, positive_int
from scripts._io import write_json
from scripts._materialization import status_value
from zhuyin import _runtime
from zhuyin.datasets.wmt19 import translations, wmt19
from zhuyin.datasets.wmt19._direction import DIRECTIONS
from zhuyin.datasets.wmt19._direction import branch as direction
from zhuyin.datasets.wmt19._filter_policy import Stage, policy
from zhuyin.datasets.wmt19.translation import (
    DEFAULT_FRAGMENT_SAMPLES as TRANSLATION_DECISION_SAMPLES,
)
from zhuyin.datasets.wmt19.translation import WMT19TranslationLanguage
from zhuyin.env import context, dynamic_home

if TYPE_CHECKING:
    from zhuyin.datasets.wmt19.translation_speech import WMT19TranslationSpeech

DEFAULT_SAMPLES = 1_000
DEFAULT_BATCH_SIZE = 16
DEFAULT_NUM_WORKERS = 1
DEFAULT_COMMIT_SAMPLES = 64
DEFAULT_MAX_SHARD_SAMPLES = 1_000

SPEECH_FILTER_NAME = "wmt19_translation_speech_quality_v1"
SPEECH_FILTER_RULE_ID = "wmt19_translation_speech_quality"
SPEECH_FILTER_VERSION = "1"

_BRANCHES = tuple(item.branch_id for item in DIRECTIONS)
_PROFILE = SpeechQualityProfile()
_EVALUATOR_CONFIG = SpeechEvaluatorConfig()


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

    audit_parser = subparsers.add_parser("audit", help="evaluate the requested fixed prefix")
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
class SpeechQualityFactory:
    """Construct the pinned evaluator inside an AnyDataset filter worker."""

    def __call__(self) -> SpeechQuality:
        device = os.environ.get("ANYDATASET_FILTER_DEVICE")
        if not device:
            raise RuntimeError("ANYDATASET_FILTER_DEVICE must be set for speech audit workers.")
        evaluator = _EVALUATOR_CONFIG.evaluator(
            SpeechEvaluatorLoadOptions(
                whisper=WhisperLoadOptions(device=device, local_files_only=True),
                utmos=UTMOSLoadOptions(
                    device=device,
                    allow_remote_code=True,
                    local_files_only=True,
                ),
            )
        )
        return SpeechQuality(profile=_PROFILE, evaluator=evaluator)


@dataclass(frozen=True)
class SpeechAuditCapability:
    """Semantic contract preserved by speech evaluator implementations."""

    evaluator_identity: str
    rule_id: str
    version: str
    content_id: str


SPEECH_AUDIT_OVERRIDES: _runtime.Overrides[FilterFactory] = _runtime.Overrides()


def speech_audit_entry() -> _runtime.Entry[FilterFactory]:
    """Return the runtime entry for the pinned audit evaluator."""

    return _runtime.Entry(
        key="wmt19.translation_speech.audit",
        capability=SpeechAuditCapability(
            evaluator_identity=_EVALUATOR_CONFIG.semantic_id(),
            rule_id=SPEECH_FILTER_RULE_ID,
            version=SPEECH_FILTER_VERSION,
            content_id=_speech_filter_content_id(),
        ),
        base=SpeechQualityFactory(),
    )


def speech_filter_rule(factory: FilterFactory | None = None) -> FilterRule:
    """Return the immutable audit rule identity for generated bilingual speech."""

    return FilterRule(
        SPEECH_FILTER_NAME,
        SpeechQualityFactory() if factory is None else factory,
        rule_id=SPEECH_FILTER_RULE_ID,
        version=SPEECH_FILTER_VERSION,
        content_id=_speech_filter_content_id(),
    )


@dataclass(frozen=True)
class SpeechDatasetFactory:
    """Open one fixed model-v2-selected prefix from the cycle-speaker v1 store."""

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
        selected = self.open_selected()
        try:
            if self.samples > len(selected):
                raise RuntimeError(
                    f"speech audit requested {self.samples} samples, but only "
                    f"{len(selected)} are available."
                )
            return OrderedIndexView(selected, tuple(range(self.samples)))
        except BaseException:
            _close(selected)
            raise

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

    def source(self) -> WMT19TranslationLanguage:
        """Return the public unfiltered translation branch."""

        return translations(
            root=self.translation_root,
            staging_dir=self.translation_staging_dir,
            split=self.split,
            filter=None,
        ).language(direction(self.branch).target_language)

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
        payload = {
            "branch": self.branch,
            "samples": self.samples,
            "speech_input_id": speech.input_id,
            "translation_filter": {
                "content_id": stage.rule.content_id,
                "labels": stage.labels,
                "metrics": stage.metrics,
                "rule_id": stage.rule.rule_id,
                "version": stage.rule.version,
            },
        }
        return "wmt19-translation-speech-audit-v1:" + _digest(payload)


@dataclass(frozen=True)
class _TranslationBranchFactory:
    source: WMT19TranslationLanguage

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


def _translation_decisions(source: WMT19TranslationLanguage) -> DecisionView:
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
                    **_decision_status(audit_status),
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
    runtime = _runtime.resolve(
        speech_audit_entry(),
        options.device,
        overrides=SPEECH_AUDIT_OVERRIDES,
    )
    quality_factory = runtime.implementations[0]
    report: dict[str, object] = {}
    for branch, factory in factories.items():
        decisions = _audit_decisions(factory, quality_factory=quality_factory)
        before = decisions.status()
        while before.completed_samples < before.total_samples:
            after = decisions.produce(
                device=runtime.devices,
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
            summary = _summary(decisions)
            summary.update(
                {
                    "completed_samples": before.completed_samples,
                    "input_id": factory.input_id,
                    "evaluator_identity": _EVALUATOR_CONFIG.semantic_id(),
                    "evaluator": _EVALUATOR_CONFIG.semantic_payload(),
                }
            )
            report[branch] = summary
            branch_path = root / f"{branch}.json"
            write_json(branch_path, summary)
        finally:
            _close(result)
    output = {
        "branches": report,
        "evaluator": _EVALUATOR_CONFIG.semantic_payload(),
        "evaluator_identity": _EVALUATOR_CONFIG.semantic_id(),
        "profile": _profile_payload(),
        "rule": {
            "content_id": speech_filter_rule().content_id,
            "name": SPEECH_FILTER_NAME,
            "rule_id": SPEECH_FILTER_RULE_ID,
            "version": SPEECH_FILTER_VERSION,
        },
    }
    path = root / "summary.json"
    write_json(path, output)
    return {**output, "summary_path": str(path)}


def _audit_decisions(
    factory: SpeechDatasetFactory,
    *,
    quality_factory: FilterFactory | None = None,
) -> DecisionView:
    return speech_filter_rule(quality_factory).bind(
        dataset_factory=factory,
        labels=QualityLabel.ACCEPT.value,
        input_id=factory.input_id,
        metrics=True,
    )


def _decision_status(status: DecisionStatus) -> dict[str, object]:
    return {
        "completed_samples": status.completed_samples,
        "expected_samples": status.total_samples,
        "complete": status.completed_samples == status.total_samples,
        "counts": dict(status.counts),
    }


class _MetricsDataset(Protocol):
    def iter_metrics(self) -> Iterable[DecisionRecord]: ...


def _summary(dataset: _MetricsDataset) -> dict[str, object]:
    labels: Counter[str] = Counter()
    flags: Counter[str] = Counter()
    role_metrics: dict[str, dict[str, list[float]]] = {}
    for row in dataset.iter_metrics():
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


def _speech_filter_content_id() -> str:
    return _digest(
        {
            "evaluator_identity": _EVALUATOR_CONFIG.semantic_id(),
            "profile": _profile_payload(),
        }
    )


def _profile_payload() -> dict[str, float | None]:
    return {
        "max_duration_seconds": _PROFILE.max_duration_seconds,
        "max_seconds_per_text_unit": _PROFILE.max_seconds_per_text_unit,
        "max_wer": _PROFILE.max_wer,
        "min_bleu": _PROFILE.min_bleu,
        "min_chrf": _PROFILE.min_chrf,
        "min_peak_amplitude": _PROFILE.min_peak_amplitude,
        "min_utmos": _PROFILE.min_utmos,
    }


def _digest(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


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
