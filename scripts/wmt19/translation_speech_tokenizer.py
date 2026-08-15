"""Inspect or produce tokenizer views over WMT19 translation speech."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, cast

from anydataset.filter import DecisionStatus
from anydataset.store import MaterializationStatus

from scripts._argparse import (
    non_negative_int,
    optional_positive_int,
    positive_float,
    positive_int,
)
from scripts._io import write_json
from scripts._materialization import FollowOptions, follow, status_value
from scripts.wmt19.translation_speech import (
    SpeechReportResource,
    TranslationSpeechConfig,
    add_translation_speech_arguments,
    resource_value,
    translation_speech_config,
)
from zhuyin._audio_tokenizer_bindings import (
    audio_tokenizer_binding,
    audio_tokenizer_names,
)

Command = Literal["status", "produce"]
Device = str | tuple[str, ...]


class TokenizerView(Protocol):
    def status(self) -> MaterializationStatus: ...

    def produce(
        self,
        *,
        device: Device,
        max_new_samples: int,
        max_shard_samples: int,
        batch_size: int,
        commit_samples: int | None,
        num_workers: int,
        prefetch_factor: int | None,
        write_workers: int,
        write_prefetch: int | None,
    ) -> MaterializationStatus: ...


class TokenizerSpeechResource(SpeechReportResource, Protocol):
    def quality(self) -> TokenizerSpeechResource: ...

    def quality_decisions(self) -> QualityDecisions: ...

    def status(self) -> MaterializationStatus: ...

    def selection_status(self) -> MaterializationStatus: ...

    def tokenize(
        self,
        tokenizer: str,
        *,
        root: Path | None = None,
    ) -> TokenizerView: ...


class QualityDecisions(Protocol):
    def status(self) -> DecisionStatus: ...


@dataclass(frozen=True)
class TokenizerStatusConfig:
    """Read-only speech/tokenizer coverage operation."""

    resource: TranslationSpeechConfig
    tokenizer: str
    token_root: Path | None = None
    command: Literal["status"] = "status"


@dataclass(frozen=True)
class TokenizerProduceOptions:
    """Operational tokenizer materialization policy."""

    device: Device = "auto"
    max_shard_samples: int = 100_000
    batch_size: int = 1
    commit_samples: int | None = None
    num_workers: int = 0
    prefetch_factor: int | None = None
    write_workers: int = 1
    write_prefetch: int | None = None
    follow: FollowOptions = FollowOptions()
    report: Path | None = None


@dataclass(frozen=True)
class TokenizerProduceConfig:
    """One provider-neutral translation-speech tokenizer operation."""

    resource: TranslationSpeechConfig
    tokenizer: str
    token_root: Path | None
    options: TokenizerProduceOptions
    command: Literal["produce"] = "produce"


TokenizerConfig = TokenizerStatusConfig | TokenizerProduceConfig


def main(argv: Sequence[str] | None = None) -> int:
    """Run one typed tokenizer status or producer operation."""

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


def run(config: TokenizerConfig) -> dict[str, object]:
    """Execute one configured status or produce command."""

    if isinstance(config, TokenizerStatusConfig):
        return status(config)
    return produce(config)


def status(config: TokenizerStatusConfig) -> dict[str, object]:
    """Inspect quality-gated coverage without loading model backends."""

    _translation, speech = config.resource.resources()
    speech = _quality_resource(cast(TokenizerSpeechResource, speech))
    view = speech.tokenize(config.tokenizer, root=config.token_root)
    quality_status = _quality_status(speech)
    return _status_report(
        config.resource,
        config.tokenizer,
        speech,
        quality_status=quality_status,
        speech_status=speech.status(),
        token_status=view.status(),
    )


def produce(config: TokenizerProduceConfig) -> dict[str, object]:
    """Follow the committed speech-quality selection through tokenization."""

    _translation, speech = config.resource.resources()
    speech = _quality_resource(cast(TokenizerSpeechResource, speech))
    view = speech.tokenize(config.tokenizer, root=config.token_root)
    quality_status = _quality_status(speech)
    options = config.options

    def produce_samples(samples: int) -> MaterializationStatus:
        return view.produce(
            device=options.device,
            max_new_samples=samples,
            max_shard_samples=options.max_shard_samples,
            batch_size=options.batch_size,
            commit_samples=options.commit_samples,
            num_workers=options.num_workers,
            prefetch_factor=options.prefetch_factor,
            write_workers=options.write_workers,
            write_prefetch=options.write_prefetch,
        )

    descriptor = audio_tokenizer_binding(config.tokenizer)
    result = follow(
        upstream_status=speech.selection_status,
        derived_status=view.status,
        produce=produce_samples,
        event_fields={
            "branch": config.resource.branch,
            "provider": speech.provider,
            "tokenizer": config.tokenizer,
        },
        options=options.follow,
        emit=_event,
    )
    report: dict[str, object] = {
        "branch": config.resource.branch,
        "speech": resource_value(config.resource, speech),
        "quality_gate": _quality_status_value(quality_status),
        "tokenizer": {
            "name": config.tokenizer,
            "output_dir": str(result.status.output_dir),
            "output_view": descriptor.output.value,
            "provider_id": descriptor.provider_id,
        },
        "device": _device_value(options.device),
        "elapsed_seconds": result.elapsed_seconds,
        "iterations": result.iterations,
        "recent_events": list(result.recent_events),
        "status": status_value(result.status),
        "execution": {
            "batch_size": options.batch_size,
            "commit_samples": options.commit_samples,
            "max_new_samples": options.follow.max_new_samples,
            "max_shard_samples": options.max_shard_samples,
            "num_workers": options.num_workers,
            "write_workers": options.write_workers,
        },
    }
    if options.report is not None:
        write_json(options.report, report)
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse strict status/produce subcommands."""

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser("status", help="inspect durable coverage")
    _view_arguments(status_parser)

    produce_parser = subparsers.add_parser(
        "produce",
        help="follow committed speech through tokenizer production",
    )
    _view_arguments(produce_parser)
    device_group = produce_parser.add_mutually_exclusive_group()
    device_group.add_argument("--device")
    device_group.add_argument("--devices", nargs="+")
    produce_parser.add_argument("--max-shard-samples", type=positive_int, default=100_000)
    produce_parser.add_argument("--batch-size", type=positive_int, default=1)
    produce_parser.add_argument("--commit-samples", type=positive_int)
    produce_parser.add_argument("--num-workers", type=non_negative_int, default=0)
    produce_parser.add_argument("--prefetch-factor", type=optional_positive_int)
    produce_parser.add_argument("--write-workers", type=non_negative_int, default=1)
    produce_parser.add_argument("--write-prefetch", type=optional_positive_int)
    produce_parser.add_argument("--max-new-samples", type=positive_int)
    produce_parser.add_argument("--once", action="store_true")
    produce_parser.add_argument("--poll-interval", type=positive_float, default=30.0)
    produce_parser.add_argument("--recent-events", type=positive_int, default=16)
    produce_parser.add_argument("--report", type=Path)

    args = parser.parse_args(argv)
    if args.command == "produce":
        devices = tuple(args.devices) if args.devices is not None else (args.device or "auto")
        invalid = (devices,) if isinstance(devices, str) else devices
        if any(not _production_device(device) for device in invalid):
            parser.error("production requires auto or cuda:<index> devices")
        if not isinstance(devices, str) and "auto" in devices:
            parser.error("--devices requires explicit cuda:<index> devices")
    return args


def config_from_args(args: argparse.Namespace) -> TokenizerConfig:
    """Convert parsed arguments into one typed tokenizer command."""

    resource = translation_speech_config(args)
    if args.command == "status":
        return TokenizerStatusConfig(resource, args.tokenizer, args.token_root)
    device: Device = (
        tuple(args.devices)
        if args.devices is not None
        else (args.device or "auto")
    )
    return TokenizerProduceConfig(
        resource,
        args.tokenizer,
        args.token_root,
        TokenizerProduceOptions(
            device=device,
            max_shard_samples=args.max_shard_samples,
            batch_size=args.batch_size,
            commit_samples=args.commit_samples,
            num_workers=args.num_workers,
            prefetch_factor=(None if args.num_workers == 0 else args.prefetch_factor),
            write_workers=args.write_workers,
            write_prefetch=(None if args.write_workers == 0 else args.write_prefetch),
            follow=FollowOptions(
                max_new_samples=args.max_new_samples,
                once=args.once,
                poll_interval=args.poll_interval,
                recent_events=args.recent_events,
            ),
            report=args.report,
        ),
    )


def _view_arguments(parser: argparse.ArgumentParser) -> None:
    add_translation_speech_arguments(parser)
    parser.add_argument("--tokenizer", choices=audio_tokenizer_names(), required=True)
    parser.add_argument("--token-root", type=Path)


def _status_report(
    resource: TranslationSpeechConfig,
    tokenizer: str,
    speech: TokenizerSpeechResource,
    *,
    quality_status: DecisionStatus,
    speech_status: MaterializationStatus,
    token_status: MaterializationStatus,
) -> dict[str, object]:
    descriptor = audio_tokenizer_binding(tokenizer)
    return {
        "branch": resource.branch,
        "speech": resource_value(resource, speech),
        "speech_status": status_value(speech_status),
        "quality_gate": _quality_status_value(quality_status),
        "tokenizer": {
            "name": tokenizer,
            "output_dir": str(token_status.output_dir),
            "output_view": descriptor.output.value,
            "provider_id": descriptor.provider_id,
        },
        "tokenizer_status": status_value(token_status),
    }


def _device_value(value: Device) -> str | list[str]:
    return value if isinstance(value, str) else list(value)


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


def _production_device(value: str) -> bool:
    if value == "auto":
        return True
    prefix = "cuda:"
    return value.startswith(prefix) and value.removeprefix(prefix).isdecimal()


def _quality_resource(speech: TokenizerSpeechResource) -> TokenizerSpeechResource:
    return speech.quality()


def _quality_status(speech: TokenizerSpeechResource) -> DecisionStatus:
    return speech.quality_decisions().status()


def _quality_status_value(status: DecisionStatus) -> dict[str, object]:
    return {
        "available_samples": status.total_samples,
        "completed_samples": status.completed_samples,
        "complete": status.completed_samples == status.total_samples,
        "counts": dict(status.counts),
    }


if __name__ == "__main__":
    raise SystemExit(main())
