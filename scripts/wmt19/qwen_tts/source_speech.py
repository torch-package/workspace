"""Materialize paired Qwen speech directly from native WMT19 text pairs.

This workflow skips generated machine translation. Each source row retains the
native WMT19 source/target texts, assigns one shared Qwen speaker to both roles,
and publishes one atomic paired-audio sample.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from scripts._argparse import non_negative_int, positive_int
from scripts._io import write_json
from zhuyin.datasets.wmt19 import WMT19

DEFAULT_SPLIT = "validation"
DEFAULT_SPEAKERS = ("vivian", "ryan")
DEFAULT_BATCH_SIZE = 4
DEFAULT_MAX_CONCURRENCY = 4
DEFAULT_FRAGMENT_SAMPLES = 64


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = run(args)
    if args.report is not None:
        write_json(args.report, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def run(args: argparse.Namespace) -> dict[str, object]:
    speakers = DEFAULT_SPEAKERS if args.speaker_id is None else tuple(args.speaker_id)
    speech = WMT19(split=args.split).synthesize(
        "qwen",
        root=args.root,
        speaker_ids=speakers,
        cache_dir=args.cache_dir if args.command == "produce" else None,
        local_files_only=args.local_files_only if args.command == "produce" else True,
        max_concurrency=(
            args.max_concurrency
            if args.command == "produce"
            else DEFAULT_MAX_CONCURRENCY
        ),
    )
    if args.command == "status":
        status = speech.status()
    else:
        devices: str | tuple[str, ...] = tuple(args.device or ()) or args.devices
        status = speech.produce(
            device=devices,
            max_new_samples=args.max_new_samples,
            max_shard_samples=args.max_shard_samples,
            batch_size=args.batch_size,
            commit_samples=args.fragment_samples,
            num_workers=args.num_workers,
            prefetch_factor=(None if args.num_workers == 0 else args.prefetch_factor),
            write_workers=args.write_workers,
            write_prefetch=(None if args.write_workers == 0 else args.write_prefetch),
        )
    return {
        "command": args.command,
        "config": {
            "split": args.split,
            "root": None if args.root is None else str(args.root),
            "speaker_ids": list(speakers),
        },
        "status": status.to_dict(),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    status = commands.add_parser("status")
    produce = commands.add_parser("produce")
    for command in (status, produce):
        command.add_argument("--split", default=DEFAULT_SPLIT)
        command.add_argument("--root", type=Path)
        command.add_argument("--speaker-id", action="append", type=_non_empty)
        command.add_argument("--report", type=Path)
    _add_execution_args(produce)
    return parser.parse_args(argv)


def _add_execution_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--device", action="append", type=_non_empty)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-concurrency", type=positive_int, default=DEFAULT_MAX_CONCURRENCY)
    parser.add_argument("--batch-size", type=positive_int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-new-samples", type=positive_int)
    parser.add_argument("--max-shard-samples", type=positive_int, default=100_000)
    parser.add_argument(
        "--fragment-samples",
        type=positive_int,
        default=DEFAULT_FRAGMENT_SAMPLES,
    )
    parser.add_argument("--num-workers", type=non_negative_int, default=0)
    parser.add_argument("--prefetch-factor", type=positive_int, default=2)
    parser.add_argument("--write-workers", type=non_negative_int, default=1)
    parser.add_argument("--write-prefetch", type=positive_int, default=2)


def _non_empty(value: str) -> str:
    if not value:
        raise argparse.ArgumentTypeError("value must be non-empty")
    return value


if __name__ == "__main__":
    main()
