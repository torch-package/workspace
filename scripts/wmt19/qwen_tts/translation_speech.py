"""Continuously advance one WMT19 translation-to-Qwen-speech branch."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Mapping, Sequence
from math import isfinite
from pathlib import Path
from typing import Any

from anydataset import Lang
from anydataset.dataset import CostBatching

from zhuyin.datasets.wmt19 import translations
from zhuyin.datasets.wmt19._qwen_translation_speech import QwenSpeechPromptCost
from zhuyin.datasets.wmt19.translation_speech import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_FRAGMENT_SAMPLES,
    DEFAULT_QWEN_COST_BATCHING,
    DEFAULT_SPEAKER_SEED,
    DEFAULT_SPEAKERS,
)
from zhuyin.env import context


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        language = Lang.EN if args.branch == "zh-en" else Lang.ZH
        translation = translations(
            root=args.translation_root,
            staging_dir=args.translation_staging_dir,
            split=args.split,
            filter=None,
        ).language(language)
        speech = translation.synthesize(
            root=args.root,
            staging_dir=args.staging_dir,
            speaker_ids=args.speaker_ids,
            speaker_seed=args.speaker_seed,
        )
        if args.status:
            print(json.dumps(_report(translation.status(), speech.status()), indent=2))
            return

        costs = _costs(args)
        cost_batching = _cost_batching(args)
        started = time.monotonic()
        events: list[dict[str, object]] = []
        while True:
            upstream = translation.status()
            before = speech.status()
            available = upstream.completed_samples - before.completed_samples
            if available < 0:
                raise RuntimeError(
                    "speech coverage exceeds its translation branch: "
                    f"{before.completed_samples} > {upstream.completed_samples}."
                )
            requested = (
                min(available, args.max_new_samples)
                if args.max_new_samples is not None
                else available
            )
            if requested > 0:
                after = speech.produce(
                    device=args.device,
                    max_new_samples=requested,
                    batch_size=args.batch_size,
                    fragment_samples=args.fragment_samples,
                    costs=costs,
                    max_batch_memory=args.max_batch_memory,
                    cost_batching=cost_batching,
                    num_workers=args.num_workers,
                    prefetch_factor=args.prefetch_factor,
                    write_workers=args.write_workers,
                    write_prefetch=args.write_prefetch,
                    cache_dir=args.cache_dir,
                    local_files_only=args.local_files_only,
                )
            elif upstream.sealed and not before.sealed:
                after = speech.produce(
                    device=args.device,
                    max_new_samples=1,
                    batch_size=args.batch_size,
                    fragment_samples=args.fragment_samples,
                    costs=costs,
                    max_batch_memory=args.max_batch_memory,
                    cost_batching=cost_batching,
                    num_workers=args.num_workers,
                    prefetch_factor=args.prefetch_factor,
                    write_workers=args.write_workers,
                    write_prefetch=args.write_prefetch,
                    cache_dir=args.cache_dir,
                    local_files_only=args.local_files_only,
                )
            else:
                after = before

            event = {
                "branch": args.branch,
                "translation": _status_value(upstream),
                "before": _status_value(before),
                "after": _status_value(after),
                "requested_samples": requested,
            }
            events.append(event)
            print(json.dumps(event, sort_keys=True), flush=True)

            if after.sealed or args.once or args.max_new_samples is not None:
                break
            time.sleep(args.poll_interval)

        report = {
            "branch": args.branch,
            "device": args.device,
            "elapsed_seconds": time.monotonic() - started,
            "events": events,
            "max_batch_memory": args.max_batch_memory,
            "cost_batching": (None if cost_batching is None else cost_batching.fields()),
            "output_dir": str(speech.output_dir),
            "speaker_ids": list(args.speaker_ids),
            "speaker_seed": args.speaker_seed,
        }
        if args.report is not None:
            _write_json(args.report, report)
        print(json.dumps(report, indent=2, sort_keys=True))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=("zh-en", "en-zh"), required=True)
    parser.add_argument("--translation-root", type=Path)
    parser.add_argument("--translation-staging-dir", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--staging-dir", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", default="train")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--speaker-id", action="append", dest="speaker_ids")
    parser.add_argument(
        "--speaker-seed",
        type=_non_negative_int,
        default=DEFAULT_SPEAKER_SEED,
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=DEFAULT_BATCH_SIZE,
    )
    parser.add_argument(
        "--fragment-samples",
        type=_positive_int,
        default=DEFAULT_FRAGMENT_SAMPLES,
    )
    parser.add_argument("--max-batch-memory", type=_positive_int)
    parser.add_argument(
        "--cost-aggregation",
        choices=("sum", "padded_max"),
        default="sum",
    )
    parser.add_argument("--planning-window", type=_positive_int, default=256)
    parser.add_argument(
        "--max-padding-ratio",
        type=_non_negative_float,
        default=0.2,
    )
    parser.add_argument(
        "--oldest-pending-policy",
        choices=("singleton", "include", "defer"),
        default=DEFAULT_QWEN_COST_BATCHING.oldest_pending_policy,
    )
    parser.add_argument("--write-workers", type=_non_negative_int, default=1)
    parser.add_argument("--write-prefetch", type=_optional_positive_int)
    parser.add_argument("--num-workers", type=_non_negative_int, default=0)
    parser.add_argument("--prefetch-factor", type=_optional_positive_int)
    parser.add_argument("--max-new-samples", type=_positive_int)
    parser.add_argument("--poll-interval", type=_positive_float, default=30.0)
    args = parser.parse_args(argv)
    args.speaker_ids = tuple(args.speaker_ids or DEFAULT_SPEAKERS)
    if not args.status and not args.device.startswith("cuda:"):
        parser.error("production requires a cuda device")
    if args.root is not None and args.root == args.staging_dir:
        parser.error("root and staging-dir must be distinct")
    return args


def _report(translation_status: Any, speech_status: Any) -> dict[str, object]:
    return {
        "translation": _status_value(translation_status),
        "speech": _status_value(speech_status),
    }


def _status_value(status: Any) -> dict[str, object]:
    return {
        "expected_samples": status.expected_samples,
        "completed_samples": status.completed_samples,
        "sealed": status.sealed,
    }


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _costs(args: argparse.Namespace) -> QwenSpeechPromptCost | None:
    if args.max_batch_memory is None:
        return None
    return QwenSpeechPromptCost(args.cache_dir, args.local_files_only)


def _cost_batching(args: argparse.Namespace) -> CostBatching | None:
    if args.max_batch_memory is None:
        return None
    return CostBatching(
        cost_aggregation=args.cost_aggregation,
        planning_window=args.planning_window,
        max_padding_ratio=args.max_padding_ratio,
        oldest_pending_policy=args.oldest_pending_policy,
    )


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


def _optional_positive_int(value: str) -> int:
    return _positive_int(value)


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if not isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("value must be finite and non-negative")
    return parsed


if __name__ == "__main__":
    main()
