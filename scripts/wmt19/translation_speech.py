"""Inspect or produce one provider-neutral WMT19 translation-speech branch."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

from anydataset.dataset import CostBatching
from anydataset.store import MaterializationStatus

from scripts._argparse import (
    non_negative_float,
    non_negative_int,
    optional_positive_int,
    positive_float,
    positive_int,
)
from scripts._io import write_json
from scripts._materialization import FollowOptions, follow, status_value
from scripts.wmt19._workspace import DEFAULT_PROMPT_ID
from zhuyin.datasets.wmt19 import wmt19
from zhuyin.datasets.wmt19 import translations
from zhuyin.datasets.wmt19.translation import DIRECTIONS, Direction, direction_for_branch
from zhuyin.datasets.wmt19.translation_speech import (
    DEFAULT_FRAGMENT_SAMPLES,
    DEFAULT_PROVIDER,
    DEFAULT_QWEN_COST_BATCHING,
    DEFAULT_SPEAKER_SEED,
    DEFAULT_SPEAKERS,
    QWEN_LINEAGES,
)

if TYPE_CHECKING:
    from zhuyin.datasets.wmt19.translation import WMT19TranslationDirection
    from zhuyin.datasets.wmt19.translation_speech import WMT19TranslationSpeech


Command = Literal["status", "produce"]
SpeechProvider = Literal["cosyvoice2", "cosyvoice3", "qwen", "moss", "spark"]
Device = str | tuple[str, ...]
SPEECH_PROVIDERS: tuple[SpeechProvider, ...] = (
    "cosyvoice2",
    "cosyvoice3",
    "qwen",
    "moss",
    "spark",
)
DEFAULT_REFERENCE_SECONDS = 3.0


@dataclass(frozen=True)
class TranslationSpeechConfig:
    """Frozen logical resource contract shared by speech and tokenizer CLIs."""

    branch: str
    provider: SpeechProvider = DEFAULT_PROVIDER
    translation_root: Path | None = None
    translation_staging_dir: Path | None = None
    translation_filter: wmt19.Filter | None = None
    speech_root: Path | None = None
    speech_staging_dir: Path | None = None
    split: str = "train"
    speaker_ids: tuple[str, ...] | None = None
    speaker_seed: int | None = None
    qwen_lineage: str | None = None
    reference_seconds: float | None = None
    reference_audio: Path | None = None
    reference_text: str | None = None
    reference_id: str = DEFAULT_PROMPT_ID
    load_vllm: bool = False
    max_concurrency: int = 1

    def __post_init__(self) -> None:
        if self.translation_filter is not None and not isinstance(
            self.translation_filter, wmt19.Filter
        ):
            raise TypeError("translation_filter must be a WMT19 Filter or None.")
        _distinct_roots(
            "translation",
            self.translation_root,
            self.translation_staging_dir,
        )
        _distinct_roots("speech", self.speech_root, self.speech_staging_dir)

    def direction(self) -> Direction:
        """Resolve the branch through the canonical WMT19 direction table."""

        return direction_for_branch(self.branch)

    def resources(
        self,
    ) -> tuple[WMT19TranslationDirection, WMT19TranslationSpeech]:
        """Construct the growing translation input and derived speech resource."""

        direction = self.direction()
        translation = translations(
            root=self.translation_root,
            staging_dir=self.translation_staging_dir,
            split=self.split,
            filter=self.translation_filter,
        ).direction(
            source=direction.source_language,
            target=direction.target_language,
        )
        speech = translation.synthesize(
            self.provider,
            root=self.speech_root,
            staging_dir=self.speech_staging_dir,
            speaker_ids=self.speaker_ids,
            speaker_seed=self.speaker_seed,
            qwen_lineage=self.qwen_lineage,
            reference_seconds=self.reference_seconds,
            reference_audio=self.reference_audio,
            reference_text=self.reference_text,
            reference_id=self.reference_id,
            load_vllm=self.load_vllm,
            max_concurrency=self.max_concurrency,
        )
        return translation, speech


@dataclass(frozen=True)
class SpeechStatusConfig:
    """Read-only translation and speech status operation."""

    resource: TranslationSpeechConfig
    command: Literal["status"] = "status"


@dataclass(frozen=True)
class SpeechProduceOptions:
    """Operational policy for one speech producer invocation."""

    device: Device = "auto"
    batch_size: int | None = None
    fragment_samples: int = DEFAULT_FRAGMENT_SAMPLES
    max_batch_memory: int | None = None
    cost_batching: CostBatching | None = None
    num_workers: int = 0
    prefetch_factor: int | None = None
    write_workers: int = 1
    write_prefetch: int | None = None
    cache_dir: Path | None = None
    local_files_only: bool = True
    follow: FollowOptions = FollowOptions()
    report: Path | None = None


@dataclass(frozen=True)
class SpeechProduceConfig:
    """One provider-neutral speech production operation."""

    resource: TranslationSpeechConfig
    options: SpeechProduceOptions
    command: Literal["produce"] = "produce"


SpeechConfig = SpeechStatusConfig | SpeechProduceConfig


class PromptCosts(Protocol):
    identity: str

    def __call__(self, row: object) -> int: ...


class SpeechReportResource(Protocol):
    """Public resource fields used by stable workflow reports."""

    @property
    def provider(self) -> str: ...

    @property
    def output_dir(self) -> Path: ...

    @property
    def resolved_qwen_lineage(self) -> str | None: ...

    @property
    def quality_input_id(self) -> str: ...


def main(argv: Sequence[str] | None = None) -> int:
    """Run one typed status or produce operation."""

    report = run(config_from_args(parse_args(argv)))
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


def run(config: SpeechConfig) -> dict[str, object]:
    """Execute one typed translation-speech command."""

    if isinstance(config, SpeechStatusConfig):
        return status(config)
    return produce(config)


def status(config: SpeechStatusConfig) -> dict[str, object]:
    """Inspect durable coverage without loading a backend or cost estimator."""

    translation, speech = config.resource.resources()
    return _status_report(
        config.resource,
        speech,
        translation=translation.status(),
        speech_status=speech.status(),
    )


def produce(config: SpeechProduceConfig) -> dict[str, object]:
    """Follow committed translations through one bounded speech producer."""

    _translation, speech = config.resource.resources()
    options = config.options
    costs: PromptCosts | None = (
        cast(
            PromptCosts,
            speech.prompt_costs(
                cache_dir=options.cache_dir,
                local_files_only=options.local_files_only,
            ),
        )
        if config.resource.provider == "qwen" and options.max_batch_memory is not None
        else None
    )

    def produce_samples(samples: int) -> MaterializationStatus:
        return speech.produce(
            device=options.device,
            max_new_samples=samples,
            batch_size=options.batch_size,
            fragment_samples=options.fragment_samples,
            costs=costs,
            max_batch_memory=options.max_batch_memory,
            cost_batching=options.cost_batching,
            num_workers=options.num_workers,
            prefetch_factor=options.prefetch_factor,
            write_workers=options.write_workers,
            write_prefetch=options.write_prefetch,
            cache_dir=options.cache_dir,
            local_files_only=options.local_files_only,
        )

    result = follow(
        upstream_status=speech.production_input_status,
        derived_status=speech.status,
        produce=produce_samples,
        event_fields={
            "branch": config.resource.branch,
            "provider": speech.provider,
        },
        options=options.follow,
        emit=_event,
    )
    report: dict[str, object] = {
        "branch": config.resource.branch,
        "speech": resource_value(config.resource, speech),
        "device": options.device,
        "elapsed_seconds": result.elapsed_seconds,
        "iterations": result.iterations,
        "recent_events": list(result.recent_events),
        "status": status_value(result.status),
        "execution": {
            "batch_size": options.batch_size,
            "cost_batching": (
                None if options.cost_batching is None else options.cost_batching.fields()
            ),
            "fragment_samples": options.fragment_samples,
            "max_batch_memory": options.max_batch_memory,
            "max_new_samples": options.follow.max_new_samples,
            "num_workers": options.num_workers,
            "write_workers": options.write_workers,
        },
    }
    if costs is not None:
        report["cost_estimator_id"] = costs.identity
    if options.report is not None:
        write_json(options.report, report)
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse strict status/produce subcommands."""

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser("status", help="inspect durable coverage")
    add_translation_speech_arguments(status_parser)

    produce_parser = subparsers.add_parser(
        "produce",
        help="follow committed translations through speech production",
    )
    add_translation_speech_arguments(produce_parser)
    _produce_arguments(produce_parser)

    args = parser.parse_args(argv)
    if args.speech_root is not None and args.speech_root == args.speech_staging_dir:
        parser.error("speech-root and speech-staging-dir must be distinct")
    if args.translation_root is not None and args.translation_root == args.translation_staging_dir:
        parser.error("translation-root and translation-staging-dir must be distinct")
    if args.command == "produce":
        devices = tuple(args.devices) if args.devices is not None else (args.device or "auto")
        selected = (devices,) if isinstance(devices, str) else devices
        if any(not _production_device(device) for device in selected):
            parser.error("production requires auto or cuda:<index> devices")
        if not isinstance(devices, str) and "auto" in devices:
            parser.error("--devices requires explicit cuda:<index> devices")
    return args


def config_from_args(args: argparse.Namespace) -> SpeechConfig:
    """Convert parsed arguments into one typed command config."""

    max_concurrency = getattr(args, "max_concurrency", 1)
    resource = translation_speech_config(args, max_concurrency=max_concurrency)
    if args.command == "status":
        return SpeechStatusConfig(resource)
    cost_batching = (
        None
        if args.max_batch_memory is None
        else CostBatching(
            cost_aggregation=args.cost_aggregation,
            planning_window=args.planning_window,
            max_padding_ratio=args.max_padding_ratio,
            oldest_pending_policy=args.oldest_pending_policy,
        )
    )
    if args.provider != "qwen" and args.max_batch_memory is not None:
        raise ValueError("max_batch_memory is only supported by the Qwen speech provider.")
    device: Device = tuple(args.devices) if args.devices is not None else (args.device or "auto")
    return SpeechProduceConfig(
        resource,
        SpeechProduceOptions(
            device=device,
            batch_size=args.batch_size,
            fragment_samples=args.fragment_samples,
            max_batch_memory=args.max_batch_memory,
            cost_batching=cost_batching,
            num_workers=args.num_workers,
            prefetch_factor=(None if args.num_workers == 0 else args.prefetch_factor),
            write_workers=args.write_workers,
            write_prefetch=(None if args.write_workers == 0 else args.write_prefetch),
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            follow=FollowOptions(
                max_new_samples=args.max_new_samples,
                once=args.once,
                poll_interval=args.poll_interval,
                recent_events=args.recent_events,
            ),
            report=args.report,
        ),
    )


def add_translation_speech_arguments(
    parser: argparse.ArgumentParser,
    *,
    branch_choices: Sequence[str] | None = None,
    branch_required: bool = True,
    branch_default: str | None = None,
) -> None:
    """Add only logical resource and frozen provider-identity arguments."""

    choices = _branch_ids() if branch_choices is None else tuple(branch_choices)
    if branch_required:
        parser.add_argument("--branch", choices=choices, required=True)
    else:
        parser.add_argument("--branch", choices=choices, default=branch_default)
    parser.add_argument("--provider", choices=SPEECH_PROVIDERS, default=DEFAULT_PROVIDER)
    parser.add_argument("--translation-root", type=Path)
    parser.add_argument("--translation-staging-dir", type=Path)
    parser.add_argument("--speech-root", type=Path)
    parser.add_argument("--speech-staging-dir", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--reference-audio", type=Path)
    parser.add_argument("--reference-text")
    parser.add_argument("--reference-id", default=DEFAULT_PROMPT_ID)
    parser.add_argument("--reference-seconds", type=positive_float)
    parser.add_argument("--load-vllm", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--speaker-id", action="append", dest="speaker_ids")
    parser.add_argument("--speaker-seed", type=non_negative_int)
    parser.add_argument("--qwen-lineage", choices=QWEN_LINEAGES)


def translation_speech_config(
    args: argparse.Namespace,
    *,
    max_concurrency: int = 1,
) -> TranslationSpeechConfig:
    """Build the shared logical resource config from parsed arguments."""

    reference_seconds = args.reference_seconds
    if reference_seconds is None and args.provider in {
        "cosyvoice2",
        "cosyvoice3",
        "moss",
    }:
        reference_seconds = DEFAULT_REFERENCE_SECONDS
    return TranslationSpeechConfig(
        branch=args.branch,
        provider=args.provider,
        translation_root=args.translation_root,
        translation_staging_dir=args.translation_staging_dir,
        speech_root=args.speech_root,
        speech_staging_dir=args.speech_staging_dir,
        split=args.split,
        speaker_ids=(None if args.speaker_ids is None else tuple(args.speaker_ids)),
        speaker_seed=args.speaker_seed,
        qwen_lineage=args.qwen_lineage,
        reference_seconds=reference_seconds,
        reference_audio=args.reference_audio,
        reference_text=args.reference_text,
        reference_id=args.reference_id,
        load_vllm=args.load_vllm,
        max_concurrency=max_concurrency,
    )


def resource_value(
    config: TranslationSpeechConfig,
    speech: SpeechReportResource,
) -> dict[str, object]:
    """Project only fields meaningful to the selected speech provider."""

    provider = speech.provider
    output_dir = speech.output_dir
    value: dict[str, object] = {
        "output_dir": str(output_dir),
        "provider": provider,
    }
    if provider == "qwen":
        lineage = speech.resolved_qwen_lineage
        if lineage is None:
            raise RuntimeError("Qwen speech resource did not resolve a lineage.")
        value["qwen_lineage"] = lineage
        value["speaker_ids"] = list(config.speaker_ids or DEFAULT_SPEAKERS)
        value["load_vllm"] = config.load_vllm
        value["max_concurrency"] = config.max_concurrency
        if lineage == "random_v2":
            value["speaker_seed"] = (
                DEFAULT_SPEAKER_SEED if config.speaker_seed is None else config.speaker_seed
            )
    elif provider in {"cosyvoice2", "cosyvoice3"}:
        value.update(
            {
                "load_vllm": config.load_vllm,
                "max_concurrency": config.max_concurrency,
                "reference_id": config.reference_id,
                "reference_seconds": config.reference_seconds,
            }
        )
    elif provider == "moss":
        value["reference_seconds"] = config.reference_seconds
    elif provider == "spark":
        value["reference_audio"] = str(config.reference_audio)
        value["reference_id"] = config.reference_id
        value["reference_text"] = config.reference_text
    return value


def resource_id(
    config: TranslationSpeechConfig,
    speech: SpeechReportResource,
) -> str:
    """Return the semantic identity for one provider-specific speech resource."""

    payload = {
        "branch": config.branch,
        "provider": speech.provider,
        "quality_input_id": speech.quality_input_id,
    }
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{config.provider}-{hashlib.sha256(encoded).hexdigest()[:16]}"


def _distinct_roots(name: str, root: Path | None, staging: Path | None) -> None:
    if root is None or staging is None:
        return
    if root.expanduser().resolve() == staging.expanduser().resolve():
        raise ValueError(f"{name}_root and {name}_staging_dir must be distinct.")


def _status_report(
    config: TranslationSpeechConfig,
    speech: WMT19TranslationSpeech,
    *,
    translation: MaterializationStatus,
    speech_status: MaterializationStatus,
) -> dict[str, object]:
    return {
        "branch": config.branch,
        "speech": resource_value(config, speech),
        "translation": status_value(translation),
        "speech_status": status_value(speech_status),
    }


def _produce_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--report", type=Path)
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--device")
    device_group.add_argument("--devices", nargs="+")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-concurrency", type=positive_int, default=1)
    parser.add_argument("--batch-size", type=positive_int)
    parser.add_argument(
        "--fragment-samples",
        type=positive_int,
        default=DEFAULT_FRAGMENT_SAMPLES,
    )
    parser.add_argument("--max-batch-memory", type=positive_int)
    parser.add_argument(
        "--cost-aggregation",
        choices=("sum", "padded_max"),
        default="sum",
    )
    parser.add_argument("--planning-window", type=positive_int, default=256)
    parser.add_argument("--max-padding-ratio", type=non_negative_float, default=0.2)
    parser.add_argument(
        "--oldest-pending-policy",
        choices=("singleton", "include", "defer"),
        default=DEFAULT_QWEN_COST_BATCHING.oldest_pending_policy,
    )
    parser.add_argument("--num-workers", type=non_negative_int, default=0)
    parser.add_argument("--prefetch-factor", type=optional_positive_int)
    parser.add_argument("--write-workers", type=non_negative_int, default=1)
    parser.add_argument("--write-prefetch", type=optional_positive_int)
    parser.add_argument("--max-new-samples", type=positive_int)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-interval", type=positive_float, default=30.0)
    parser.add_argument("--recent-events", type=positive_int, default=16)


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


def _branch_ids() -> tuple[str, ...]:
    return tuple(direction.branch_id for direction in DIRECTIONS)


def _production_device(value: str) -> bool:
    if value == "auto":
        return True
    prefix = "cuda:"
    return value.startswith(prefix) and value.removeprefix(prefix).isdecimal()


if __name__ == "__main__":
    raise SystemExit(main())
