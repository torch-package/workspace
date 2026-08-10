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
from pathlib import Path
from typing import Protocol, cast

from anydataset import FilterRule, Lang
from anydataset.dataset import DatasetUniverse, IndexIdentity, MapStyleABC, SampleIdentity
from anydataset.dataset.speaker import SpeakerAssignment, SpeakerIdDataset
from anydataset.quality.rules import QualityLabel
from anydataset.quality.speech import SpeechQuality, SpeechQualityProfile
from anydataset.types import Modality, Role, Sample

from zhuyin.datasets.wmt19 import translations, wmt19
from zhuyin.datasets.wmt19.translation import (
    DEFAULT_DATASET_ID as TRANSLATION_DATASET_ID,
)
from zhuyin.datasets.wmt19.translation import (
    DEFAULT_FRAGMENT_SAMPLES as TRANSLATION_DECISION_SAMPLES,
)
from zhuyin.datasets.wmt19.translation import (
    DEFAULT_PROVIDER_ID as TRANSLATION_PROVIDER_ID,
)
from zhuyin.datasets.wmt19.translation import WMT19TranslationLanguage
from zhuyin.datasets.wmt19.translation_speech import WMT19TranslationSpeech
from zhuyin.env import context, dynamic_home

DEFAULT_SAMPLES = 1_000
DEFAULT_BATCH_SIZE = 16
DEFAULT_NUM_WORKERS = 1
DEFAULT_COMMIT_SAMPLES = 64
DEFAULT_MAX_SHARD_SAMPLES = 1_000

SPEECH_FILTER_NAME = "wmt19_translation_speech_quality_v1"
SPEECH_FILTER_RULE_ID = "wmt19_translation_speech_quality"
SPEECH_FILTER_VERSION = "1"

_BRANCHES = ("zh-en", "en-zh")
_LEGACY_DATASET_ID = "wmt19-qwen-translation-speech-v1"
_LEGACY_INPUT_SCHEMA = "workspace-wmt19-translation-speech-input-v1"
_LEGACY_PROVIDER = "qwen"
_LEGACY_RESOURCE_DIR = Path("wmt19") / "qwen_tts" / "machine_translation" / "qwen3-0.6b"
_WHISPER_MODEL = "large-v3"
_UTMOS_REPO = "tarepan/SpeechMOS:v1.2.0"
_UTMOS_MODEL = "utmos22_strong"
_PROFILE = SpeechQualityProfile()


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        factories = {
            branch: SpeechDatasetFactory(
                branch=branch,
                translation_root=args.translation_root,
                translation_staging_dir=args.translation_staging_dir,
                speech_root=args.root,
                split=args.split,
                samples=args.samples,
            )
            for branch in _selected_branches(args.branch)
        }
        if args.command == "status":
            _status(factories)
        elif args.command == "audit":
            _audit(factories, args)
        else:
            raise AssertionError(f"unhandled command: {args.command!r}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "audit"))
    parser.add_argument("--branch", choices=(*_BRANCHES, "both"), default="both")
    parser.add_argument("--translation-root", type=Path)
    parser.add_argument("--translation-staging-dir", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", default=wmt19.DEFAULT_SPLIT)
    parser.add_argument("--samples", type=_positive_int, default=DEFAULT_SAMPLES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=_positive_int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--num-workers",
        type=_non_negative_int,
        default=DEFAULT_NUM_WORKERS,
    )
    parser.add_argument("--prefetch-factor", type=_optional_positive_int)
    parser.add_argument(
        "--commit-samples",
        type=_positive_int,
        default=DEFAULT_COMMIT_SAMPLES,
    )
    parser.add_argument(
        "--max-shard-samples",
        type=_positive_int,
        default=DEFAULT_MAX_SHARD_SAMPLES,
    )
    parser.add_argument("--write-workers", type=_non_negative_int, default=1)
    parser.add_argument("--write-prefetch", type=_optional_positive_int)
    parser.add_argument("--reports-dir", type=Path)
    args = parser.parse_args(argv)
    if args.root is None:
        parser.error("--root is required for the explicit cycle-speaker v1 store")
    return args


@dataclass(frozen=True)
class SpeechQualityFactory:
    """Construct the pinned evaluator inside an AnyDataset filter worker."""

    def __call__(self) -> SpeechQuality:
        from anytrain.evaluator.speech import (
            SpeechEvaluator,
            UTMOSEvaluator,
            WhisperASREvaluator,
        )

        device = os.environ.get("ANYDATASET_FILTER_DEVICE", "cpu")
        evaluator = SpeechEvaluator(
            asr=WhisperASREvaluator(model_name=_WHISPER_MODEL, device=device),
            utmos=UTMOSEvaluator(
                repo=_UTMOS_REPO,
                model_name=_UTMOS_MODEL,
                device=device,
                allow_remote_code=True,
            ),
        )
        return SpeechQuality(profile=_PROFILE, evaluator=evaluator)


def speech_filter_rule() -> FilterRule:
    """Return the immutable audit rule identity for generated bilingual speech."""

    return FilterRule(
        SPEECH_FILTER_NAME,
        SpeechQualityFactory(),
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
    speech_root: Path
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
            return _PrefixDataset(selected, self.samples)
        except BaseException:
            _close(selected)
            raise

    def open_selected(self) -> MapStyleABC:
        """Open the complete model-v2-selected speech prefix visible now."""

        source = self._source()
        decisions = _translation_decisions(source).open()
        speech = _CycleV1Speech(source=source, root=self.speech_root).load()
        try:
            selected = decisions.project(DatasetUniverse(speech))
            decisions = None
            speech = None
            return selected
        finally:
            _close(decisions)
            _close(speech)

    def _source(self) -> WMT19TranslationLanguage:
        return translations(
            root=self.translation_root,
            staging_dir=self.translation_staging_dir,
            split=self.split,
            filter=None,
        ).language(_target_language(self.branch))

    @property
    def input_id(self) -> str:
        source = self._source()
        speech = _CycleV1Speech(source=source, root=self.speech_root)
        translation_rule = wmt19.filter_rule(wmt19.Filter.MODEL_V2)
        payload = {
            "branch": self.branch,
            "samples": self.samples,
            # This audit intentionally reconstructs the removed v1 store identity.
            "speech_input_id": speech._input_id(),  # pyright: ignore[reportPrivateUsage]
            "translation_filter": {
                "content_id": translation_rule.content_id,
                "rule_id": translation_rule.rule_id,
                "version": translation_rule.version,
            },
        }
        return "wmt19-translation-speech-audit-v1:" + _digest(payload)


@dataclass(frozen=True)
class _TranslationBranchFactory:
    source: WMT19TranslationLanguage

    def __call__(self) -> MapStyleABC:
        return self.source.load()


def _translation_decisions(source: WMT19TranslationLanguage):
    return wmt19.filter_rule(wmt19.Filter.MODEL_V2).bind(
        dataset_factory=_TranslationBranchFactory(source),
        labels=wmt19.DEFAULT_FILTER_LABEL,
        metrics=True,
        max_new_samples=TRANSLATION_DECISION_SAMPLES,
    )


@dataclass(frozen=True)
class _CycleV1Speech(WMT19TranslationSpeech):
    """Exact reader contract for the completed cycle-speaker v1 lineage."""

    provider: str = _LEGACY_PROVIDER

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.provider != _LEGACY_PROVIDER:
            raise ValueError("cycle-speaker v1 audit requires the Qwen speech provider.")

    def _resource_dir(self) -> Path:
        return _LEGACY_RESOURCE_DIR

    def _dataset_id(self) -> str:
        return _LEGACY_DATASET_ID

    def _input_factory(self) -> _CycleSpeechInputFactory:
        return _CycleSpeechInputFactory(
            source=self.source,
            roles=self._roles(),
            speaker_ids=self._speaker_ids(),
        )

    def _input_id(self) -> str:
        # No public loader exposes the removed v1 branch identity contract.
        branch = self.source._branch()  # pyright: ignore[reportPrivateUsage]
        payload = {
            "schema": _LEGACY_INPUT_SCHEMA,
            "translation": {
                "dataset_id": TRANSLATION_DATASET_ID,
                "provider_id": TRANSLATION_PROVIDER_ID,
                "qualified_branch": branch.qualified_id,
                "request_id": branch.request_factory.input_id,
            },
            "speaker_assignment": {
                "mode": "pair-cycle",
                "speaker_ids": self._speaker_ids(),
            },
        }
        return "wmt19-translation-speech-v1:" + _digest(payload)


@dataclass(frozen=True)
class _CycleSpeechInputFactory:
    source: WMT19TranslationLanguage
    roles: tuple[Role, Role]
    speaker_ids: tuple[str, ...]

    def __call__(self) -> DatasetUniverse:
        dataset = self.source.open_live()
        try:
            if not isinstance(dataset, SampleIdentity):
                raise TypeError("translation speech input must provide stable sample_id().")
            assignment = SpeakerAssignment(self.speaker_ids, mode="cycle")
            wrapped = SpeakerIdDataset(
                dataset,
                {
                    (self.roles[0], Modality.TEXT): assignment,
                    (self.roles[1], Modality.TEXT): assignment,
                },
            )
            index_identity = (
                cast(IndexIdentity, dataset) if isinstance(dataset, IndexIdentity) else None
            )
            result = DatasetUniverse(
                wrapped,
                sample_identity=dataset,
                index_identity=index_identity,
            )
            dataset = None
            return result
        finally:
            _close(dataset)


class _PrefixDataset(MapStyleABC):
    def __init__(self, dataset: MapStyleABC, samples: int) -> None:
        if not isinstance(dataset, SampleIdentity):
            _close(dataset)
            raise TypeError("speech audit dataset must provide stable sample_id().")
        try:
            available = len(dataset)
        except BaseException:
            _close(dataset)
            raise
        if available < samples:
            _close(dataset)
            raise RuntimeError(
                f"speech audit requested {samples} samples, but only {available} are available."
            )
        self._dataset = dataset
        self._samples = samples
        self._closed = False

    def __len__(self) -> int:
        self._ensure_open()
        return self._samples

    def __getitem__(self, index: int) -> Sample:
        self._ensure_open()
        return self._dataset[_position(index, len(self))]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        self._ensure_open()
        local = tuple(_position(index, len(self)) for index in indexes)
        getitems = getattr(self._dataset, "__getitems__", None)
        if callable(getitems):
            values = getitems(local)
            if not isinstance(values, Sequence):
                raise TypeError("speech audit batch read must return a sequence.")
            result = list(cast(Sequence[Sample], values))
            if len(result) != len(local):
                raise ValueError("speech audit batch read returned the wrong sample count.")
            return result
        return [self._dataset[index] for index in local]

    def sample_id(self, index: int) -> str:
        self._ensure_open()
        identity = cast(SampleIdentity, self._dataset)
        return identity.sample_id(_position(index, len(self)))

    def cost_row(self, index: int):
        self._ensure_open()
        return self._dataset.cost_row(_position(index, len(self)))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _close(self._dataset)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("speech audit dataset is closed.")


def _status(factories: Mapping[str, SpeechDatasetFactory]) -> None:
    report: dict[str, dict[str, object]] = {}
    for branch, factory in factories.items():
        dataset = factory.open_selected()
        try:
            report[branch] = {
                "available_samples": len(dataset),
                "requested_samples": factory.samples,
                "input_id": factory.input_id,
            }
        finally:
            _close(dataset)
    print(json.dumps({"branches": report}, indent=2, sort_keys=True))


def _audit(
    factories: Mapping[str, SpeechDatasetFactory],
    args: argparse.Namespace,
) -> None:
    root = args.reports_dir or dynamic_home() / "debug" / "wmt19-translation-speech-audit-v1"
    report: dict[str, object] = {}
    for branch, factory in factories.items():
        rule = speech_filter_rule()
        result = rule.apply_with_report(
            dataset_factory=factory,
            labels=QualityLabel.ACCEPT.value,
            input_id=factory.input_id,
            metrics=True,
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            commit_samples=args.commit_samples,
            max_shard_samples=args.max_shard_samples,
            write_workers=args.write_workers,
            write_prefetch=args.write_prefetch,
        )
        try:
            summary = _summary(result.dataset)
            summary.update(
                {
                    "cache_hit": result.report.cache_hit,
                    "elapsed_seconds": result.report.elapsed_seconds,
                    "input_id": factory.input_id,
                    "samples_per_second": result.report.samples_per_second,
                }
            )
            report[branch] = summary
        finally:
            _close(result.dataset)
    output = {
        "branches": report,
        "profile": _profile_payload(),
        "rule": {
            "content_id": speech_filter_rule().content_id,
            "name": SPEECH_FILTER_NAME,
            "rule_id": SPEECH_FILTER_RULE_ID,
            "version": SPEECH_FILTER_VERSION,
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    path = root / "summary.json"
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({**output, "summary_path": str(path)}, indent=2, sort_keys=True))


class _MetricsDataset(Protocol):
    def iter_metrics(self) -> Iterable[Mapping[str, object]]: ...


def _summary(dataset: _MetricsDataset) -> dict[str, object]:
    labels: Counter[str] = Counter()
    flags: Counter[str] = Counter()
    role_metrics: dict[str, dict[str, list[float]]] = {}
    for row in dataset.iter_metrics():
        label, metrics = _metric_row(row)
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
                metrics_by_name.setdefault(name, []).append(float(value))
    return {
        "flag_counts": dict(flags.most_common()),
        "label_counts": dict(labels),
        "metrics": {
            role: {name: _numeric_summary(values) for name, values in metrics.items()}
            for role, metrics in role_metrics.items()
        },
    }


def _metric_row(row: Mapping[str, object]) -> tuple[str, Mapping[str, object]]:
    label = row.get("label")
    if not isinstance(label, str) or not label:
        raise TypeError("speech filter metric label must be a non-empty string.")
    metrics = _string_mapping(row.get("metrics"), "speech filter metric payload")
    return label, metrics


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
    return values[round((len(values) - 1) * fraction)]


def _speech_filter_content_id() -> str:
    return _digest(
        {
            "profile": _profile_payload(),
            "utmos": {"model": _UTMOS_MODEL, "repo": _UTMOS_REPO},
            "whisper": {"model": _WHISPER_MODEL},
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


def _target_language(branch: str) -> Lang:
    return Lang.EN if branch == "zh-en" else Lang.ZH


def _position(index: int, length: int) -> int:
    value = index + length if index < 0 else index
    if value < 0 or value >= length:
        raise IndexError(index)
    return value


def _close(value: object) -> None:
    close = getattr(value, "close", None)
    if callable(close):
        close()


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _optional_positive_int(value: str) -> int | None:
    if value.lower() == "none":
        return None
    return _positive_int(value)


if __name__ == "__main__":
    main()
