"""Continuously materialize one tokenizer view over a translation-speech branch."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anydataset import Lang

from zhuyin.datasets._audio_tokenizers import audio_tokenizer
from zhuyin.datasets.wmt19 import translations
from zhuyin.datasets.wmt19.translation_speech import (
    DEFAULT_SPEAKERS,
    QWEN_LINEAGES,
)
from zhuyin.env import context


@dataclass(frozen=True)
class TokenizerConfig:
    """Resolved input and execution settings for one branch/tokenizer pair."""

    branch: str
    tokenizer: str
    translation_root: Path | None
    translation_staging_dir: Path | None
    speech_root: Path | None
    speech_staging_dir: Path | None
    token_root: Path | None
    split: str
    device: str
    speaker_ids: tuple[str, ...]
    speaker_seed: int | None
    qwen_lineage: str | None
    max_new_samples: int | None
    max_shard_samples: int
    batch_size: int
    commit_samples: int | None
    num_workers: int
    prefetch_factor: int | None
    write_workers: int
    write_prefetch: int | None
    poll_interval: float
    once: bool
    status: bool


def main(argv: Sequence[str] | None = None) -> int:
    """Run one status or bounded/continuous translation-speech tokenizer step."""

    config = config_from_args(parse_args(argv))
    with context():
        output = run(config)
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def run(config: TokenizerConfig) -> dict[str, object]:
    """Execute one configured status or producer workflow."""

    descriptor = audio_tokenizer(config.tokenizer)
    language = Lang.EN if config.branch == "zh-en" else Lang.ZH
    translation = translations(
        root=config.translation_root,
        staging_dir=config.translation_staging_dir,
        split=config.split,
        filter=None,
    ).language(language)
    speech = translation.synthesize(
        "qwen",
        root=config.speech_root,
        staging_dir=config.speech_staging_dir,
        speaker_ids=config.speaker_ids,
        speaker_seed=config.speaker_seed,
        qwen_lineage=config.qwen_lineage,
    )
    view = speech.tokenize(config.tokenizer, root=config.token_root)

    if config.status:
        return _status_report(config, descriptor.output.value, speech.status(), view.status())

    started = time.monotonic()
    events: list[dict[str, object]] = []
    while True:
        speech_status = speech.status()
        before = view.status()
        available = speech_status.completed_samples - before.completed_samples
        if available < 0:
            raise RuntimeError(
                "tokenizer coverage exceeds speech coverage: "
                f"{before.completed_samples} > {speech_status.completed_samples}."
            )
        requested = (
            min(available, config.max_new_samples)
            if config.max_new_samples is not None
            else available
        )
        if requested > 0:
            after = view.produce(
                device=config.device,
                max_new_samples=requested,
                max_shard_samples=config.max_shard_samples,
                batch_size=config.batch_size,
                commit_samples=config.commit_samples,
                num_workers=config.num_workers,
                prefetch_factor=config.prefetch_factor,
                write_workers=config.write_workers,
                write_prefetch=config.write_prefetch,
            )
        elif speech_status.sealed and not before.sealed:
            after = view.produce(
                device=config.device,
                max_new_samples=1,
                max_shard_samples=config.max_shard_samples,
                batch_size=config.batch_size,
                commit_samples=config.commit_samples,
                num_workers=config.num_workers,
                prefetch_factor=config.prefetch_factor,
                write_workers=config.write_workers,
                write_prefetch=config.write_prefetch,
            )
        else:
            after = before

        event = {
            "branch": config.branch,
            "tokenizer": config.tokenizer,
            "speech": _status_value(speech_status),
            "before": _status_value(before),
            "after": _status_value(after),
            "requested_samples": requested,
        }
        events.append(event)
        print(json.dumps(event, sort_keys=True), flush=True)
        if after.sealed or config.once or config.max_new_samples is not None:
            break
        time.sleep(config.poll_interval)

    return {
        "branch": config.branch,
        "tokenizer": config.tokenizer,
        "qwen_lineage": config.qwen_lineage,
        "device": config.device,
        "elapsed_seconds": time.monotonic() - started,
        "events": events,
        "output_dir": str(after.output_dir),
    }


def config_from_args(args: argparse.Namespace) -> TokenizerConfig:
    """Convert CLI arguments into the typed workflow contract."""

    return TokenizerConfig(
        branch=args.branch,
        tokenizer=args.tokenizer,
        translation_root=args.translation_root,
        translation_staging_dir=args.translation_staging_dir,
        speech_root=args.speech_root,
        speech_staging_dir=args.speech_staging_dir,
        token_root=args.token_root,
        split=args.split,
        device=args.device,
        speaker_ids=tuple(args.speaker_ids or DEFAULT_SPEAKERS),
        speaker_seed=args.speaker_seed,
        qwen_lineage=args.qwen_lineage,
        max_new_samples=args.max_new_samples,
        max_shard_samples=args.max_shard_samples,
        batch_size=(
            args.batch_size
            if args.batch_size is not None
            else (16 if args.tokenizer == "glm4" else 24)
        ),
        commit_samples=args.commit_samples,
        num_workers=args.num_workers,
        prefetch_factor=(None if args.num_workers == 0 else args.prefetch_factor),
        write_workers=args.write_workers,
        write_prefetch=(None if args.write_workers == 0 else args.write_prefetch),
        poll_interval=args.poll_interval,
        once=args.once,
        status=args.status,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the public status/producer command line."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=("zh-en", "en-zh"), required=True)
    parser.add_argument("--tokenizer", choices=tuple(_tokenizer_names()), required=True)
    parser.add_argument("--translation-root", type=Path)
    parser.add_argument("--translation-staging-dir", type=Path)
    parser.add_argument("--speech-root", type=Path)
    parser.add_argument("--speech-staging-dir", type=Path)
    parser.add_argument("--token-root", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--speaker-id", action="append", dest="speaker_ids")
    parser.add_argument("--speaker-seed", type=_non_negative_int)
    parser.add_argument("--qwen-lineage", choices=QWEN_LINEAGES)
    parser.add_argument("--max-new-samples", type=_positive_int)
    parser.add_argument("--max-shard-samples", type=_positive_int, default=100_000)
    parser.add_argument("--batch-size", type=_positive_int)
    parser.add_argument("--commit-samples", type=_positive_int)
    parser.add_argument("--num-workers", type=_non_negative_int, default=0)
    parser.add_argument("--prefetch-factor", type=_positive_int, default=2)
    parser.add_argument("--write-workers", type=_non_negative_int, default=1)
    parser.add_argument("--write-prefetch", type=_positive_int, default=2)
    parser.add_argument("--poll-interval", type=_positive_float, default=30.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    if args.qwen_lineage == "cycle_v1" and args.speaker_seed is not None:
        parser.error("--speaker-seed is not valid with --qwen-lineage cycle_v1")
    if not args.status and not args.device.startswith("cuda:"):
        parser.error("production requires a cuda device")
    return args


def _status_report(
    config: TokenizerConfig,
    output: str,
    speech_status: Any,
    token_status: Any,
) -> dict[str, object]:
    return {
        "branch": config.branch,
        "tokenizer": config.tokenizer,
        "qwen_lineage": config.qwen_lineage,
        "output": output,
        "speech": _status_value(speech_status),
        "tokenizer_view": _status_value(token_status),
    }


def _status_value(status: Any) -> dict[str, object]:
    return {
        "expected_samples": status.expected_samples,
        "completed_samples": status.completed_samples,
        "sealed": status.sealed,
    }


def _tokenizer_names() -> tuple[str, ...]:
    return ("bicodec", "glm4")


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


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
