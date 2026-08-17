"""Inspect or produce tokenizer views over WMT19 translation speech."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from anydataset.store import MaterializationStatus, MaterializedViewBinding

from scripts._argparse import (
    non_negative_int,
    optional_positive_int,
    positive_float,
    positive_int,
)
from scripts._audio_tokenizers import (
    AudioTokenizerService,
    audio_tokenizer_binding,
    audio_tokenizer_names,
    audio_tokenizer_service,
    produce_audio_tokens,
)
from scripts._io import write_json
from scripts._materialization import (
    FollowOptions,
    FollowTarget,
    follow_many,
    status_value,
)
from scripts.wmt19.translation_speech import (
    SpeechReportResource,
    TranslationSpeechConfig,
    add_translation_speech_arguments,
    resource_value,
    translation_speech_config,
)
from zhuyin.datasets.wmt19.translation import DIRECTIONS

Command = Literal["status", "produce"]
Device = str | tuple[str, ...]


class TokenizerView(Protocol):
    def status(self) -> MaterializationStatus: ...

    def _binding(self) -> MaterializedViewBinding: ...


class TokenizerSpeechResource(SpeechReportResource, Protocol):
    def status(self) -> MaterializationStatus: ...

    def selection_status(self) -> MaterializationStatus: ...

    def tokenize(
        self,
        tokenizer: str,
        *,
        root: Path | None = None,
    ) -> TokenizerView: ...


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
    branch_samples: int = 1_024
    follow: FollowOptions = FollowOptions()
    report: Path | None = None


@dataclass(frozen=True)
class TokenizerProduceConfig:
    """One provider-neutral multi-branch tokenizer operation."""

    resources: tuple[TranslationSpeechConfig, ...]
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
    """Inspect physical speech/token coverage without loading model backends."""

    _translation, speech = config.resource.resources()
    view = speech.tokenize(config.tokenizer, root=config.token_root)
    return _status_report(
        config.resource,
        config.tokenizer,
        speech,
        speech_status=speech.status(),
        token_status=view.status(),
    )


def produce(config: TokenizerProduceConfig) -> dict[str, object]:
    """Follow independent physical speech branches through one provider service."""

    options = config.options
    descriptor = audio_tokenizer_binding(config.tokenizer)
    branches: list[
        tuple[TranslationSpeechConfig, TokenizerSpeechResource, TokenizerView]
    ] = []
    for resource in config.resources:
        _translation, speech = resource.resources()
        view = speech.tokenize(config.tokenizer, root=config.token_root)
        branches.append((resource, speech, view))

    with audio_tokenizer_service(config.tokenizer, options.device) as service:
        result = follow_many(
            tuple(
                _follow_target(
                    resource,
                    speech,
                    view,
                    service=service,
                    tokenizer=config.tokenizer,
                    options=options,
                )
                for resource, speech, view in branches
            ),
            step_samples=options.branch_samples,
            options=options.follow,
            emit=_event,
        )

    branch_reports = {
        resource.branch: {
            "speech": resource_value(resource, speech),
            "speech_status": status_value(speech.status()),
            "tokenizer_status": status_value(result.statuses[resource.branch]),
        }
        for resource, speech, _view in branches
    }
    report: dict[str, object] = {
        "branches": branch_reports,
        "tokenizer": {
            "name": config.tokenizer,
            "output_view": descriptor.output.value,
            "provider_id": descriptor.provider_id,
        },
        "device": _device_value(options.device),
        "elapsed_seconds": result.elapsed_seconds,
        "iterations": result.iterations,
        "requested_samples": result.requested_samples,
        "recent_events": list(result.recent_events),
        "execution": {
            "batch_size": options.batch_size,
            "branch_samples": options.branch_samples,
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
    add_translation_speech_arguments(produce_parser, branch_required=False)
    produce_parser.add_argument("--branches", nargs="+", choices=_branch_ids())
    _tokenizer_arguments(produce_parser)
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
    produce_parser.add_argument("--branch-samples", type=positive_int, default=1_024)
    produce_parser.add_argument("--max-new-samples", type=positive_int)
    produce_parser.add_argument("--once", action="store_true")
    produce_parser.add_argument("--poll-interval", type=positive_float, default=30.0)
    produce_parser.add_argument("--recent-events", type=positive_int, default=16)
    produce_parser.add_argument("--report", type=Path)

    args = parser.parse_args(argv)
    if args.command == "produce":
        if args.branch is not None and args.branches is not None:
            parser.error("--branch and --branches are mutually exclusive")
        if args.branches is not None and len(set(args.branches)) != len(args.branches):
            parser.error("--branches must not contain duplicates")
        devices = tuple(args.devices) if args.devices is not None else (args.device or "auto")
        invalid = (devices,) if isinstance(devices, str) else devices
        if any(not _production_device(device) for device in invalid):
            parser.error("production requires auto or cuda:<index> devices")
        if not isinstance(devices, str) and "auto" in devices:
            parser.error("--devices requires explicit cuda:<index> devices")
    return args


def config_from_args(args: argparse.Namespace) -> TokenizerConfig:
    """Convert parsed arguments into one typed tokenizer command."""

    if args.command == "status":
        resource = translation_speech_config(args)
        return TokenizerStatusConfig(resource, args.tokenizer, args.token_root)
    branches = (
        tuple(args.branches)
        if args.branches is not None
        else ((args.branch,) if args.branch is not None else _branch_ids())
    )
    resources = tuple(
        translation_speech_config(
            argparse.Namespace(**{**vars(args), "branch": branch})
        )
        for branch in branches
    )
    device: Device = (
        tuple(args.devices)
        if args.devices is not None
        else (args.device or "auto")
    )
    return TokenizerProduceConfig(
        resources,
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
            branch_samples=args.branch_samples,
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
    _tokenizer_arguments(parser)


def _tokenizer_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tokenizer", choices=audio_tokenizer_names(), required=True)
    parser.add_argument("--token-root", type=Path)


def _status_report(
    resource: TranslationSpeechConfig,
    tokenizer: str,
    speech: TokenizerSpeechResource,
    *,
    speech_status: MaterializationStatus,
    token_status: MaterializationStatus,
) -> dict[str, object]:
    descriptor = audio_tokenizer_binding(tokenizer)
    return {
        "branch": resource.branch,
        "speech": resource_value(resource, speech),
        "speech_status": status_value(speech_status),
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


def _follow_target(
    resource: TranslationSpeechConfig,
    speech: TokenizerSpeechResource,
    view: TokenizerView,
    *,
    service: AudioTokenizerService,
    tokenizer: str,
    options: TokenizerProduceOptions,
) -> FollowTarget:
    def produce_samples(samples: int) -> MaterializationStatus:
        return produce_audio_tokens(
            view,
            service,
            max_new_samples=samples,
            max_shard_samples=options.max_shard_samples,
            batch_size=options.batch_size,
            commit_samples=options.commit_samples,
            num_workers=options.num_workers,
            prefetch_factor=options.prefetch_factor,
            write_workers=options.write_workers,
            write_prefetch=options.write_prefetch,
        )

    return FollowTarget(
        key=resource.branch,
        upstream_status=speech.selection_status,
        derived_status=view.status,
        produce=produce_samples,
        event_fields={
            "branch": resource.branch,
            "provider": speech.provider,
            "tokenizer": tokenizer,
        },
    )


def _branch_ids() -> tuple[str, ...]:
    return tuple(direction.branch_id for direction in DIRECTIONS)


if __name__ == "__main__":
    raise SystemExit(main())
