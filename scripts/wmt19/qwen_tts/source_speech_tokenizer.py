"""Materialize BiCodec or GLM4 views over native WMT19 Qwen speech."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from scripts._argparse import non_negative_int, positive_int
from scripts._io import write_json
from zhuyin.datasets.wmt19 import WMT19

DEFAULT_SPLIT = "validation"
DEFAULT_BATCHES = {"bicodec": 24, "glm4": 16}


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = run(args)
    if args.report is not None:
        write_json(args.report, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def run(args: argparse.Namespace) -> dict[str, object]:
    speech = WMT19(split=args.split).synthesize(
        "qwen",
        root=args.source_root,
        local_files_only=True,
        max_concurrency=1,
    )
    view = speech.tokenize(args.tokenizer, root=args.token_root)
    if args.command == "status":
        status = view.status()
    else:
        status = view.produce(
            device=args.device,
            max_new_samples=args.max_new_samples,
            max_shard_samples=args.max_shard_samples,
            batch_size=args.batch_size,
            commit_samples=args.commit_samples,
            num_workers=args.num_workers,
            prefetch_factor=(None if args.num_workers == 0 else args.prefetch_factor),
            write_workers=args.write_workers,
            write_prefetch=(None if args.write_workers == 0 else args.write_prefetch),
        )
    return {
        "command": args.command,
        "config": {
            "split": args.split,
            "tokenizer": args.tokenizer,
            "source_root": None if args.source_root is None else str(args.source_root),
            "token_root": None if args.token_root is None else str(args.token_root),
            "device": args.device,
            "batch_size": args.batch_size,
            "commit_samples": args.commit_samples,
        },
        "status": status.to_dict(),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("status", "produce"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--tokenizer", choices=tuple(DEFAULT_BATCHES))
        subparser.add_argument("--split", default=DEFAULT_SPLIT)
        subparser.add_argument("--source-root", type=Path)
        subparser.add_argument("--token-root", type=Path)
        subparser.add_argument("--report", type=Path)
        if command == "produce":
            subparser.add_argument("--device", default="auto")
            subparser.add_argument("--batch-size", type=positive_int)
            subparser.add_argument("--max-new-samples", type=positive_int)
            subparser.add_argument("--max-shard-samples", type=positive_int, default=100_000)
            subparser.add_argument("--commit-samples", type=positive_int, default=64)
            subparser.add_argument("--num-workers", type=non_negative_int, default=0)
            subparser.add_argument("--prefetch-factor", type=positive_int, default=2)
            subparser.add_argument("--write-workers", type=non_negative_int, default=1)
            subparser.add_argument("--write-prefetch", type=positive_int, default=2)
    args = parser.parse_args(argv)
    if args.tokenizer is None:
        parser.error("--tokenizer is required")
    if args.command == "produce" and args.batch_size is None:
        args.batch_size = DEFAULT_BATCHES[args.tokenizer]
    return args


if __name__ == "__main__":
    main()
