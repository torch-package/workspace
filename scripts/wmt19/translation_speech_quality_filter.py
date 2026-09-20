"""Incrementally filter growing WMT19 translation speech with ASR and MOS."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Literal

from anydataset.filter import DecisionStatus
from anydataset.store import MaterializationStatus

from scripts._argparse import non_negative_int, optional_positive_int, positive_int
from scripts._io import write_json
from scripts.wmt19.translation_speech import (
    TranslationSpeechConfig,
    add_translation_speech_arguments,
    translation_speech_config,
)
from zhuyin.datasets.wmt19 import wmt19

Command = Literal["status", "produce"]
DEFAULT_COMMIT_SAMPLES = 64
DEFAULT_MAX_SHARD_SAMPLES = 1_000
DEFAULT_QUALITY_PROFILE = "generated"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    status = subparsers.add_parser("status", help="inspect text, TTS, and quality coverage")
    add_translation_speech_arguments(status)

    produce = subparsers.add_parser(
        "produce",
        help="follow growing text/TTS and append speech-quality decisions",
    )
    add_translation_speech_arguments(produce)
    produce.add_argument("--device", default="cpu")
    produce.add_argument("--batch-size", type=positive_int, default=16)
    produce.add_argument("--num-workers", type=non_negative_int, default=1)
    produce.add_argument("--prefetch-factor", type=optional_positive_int)
    produce.add_argument("--commit-samples", type=positive_int, default=DEFAULT_COMMIT_SAMPLES)
    produce.add_argument(
        "--max-shard-samples",
        type=positive_int,
        default=DEFAULT_MAX_SHARD_SAMPLES,
    )
    produce.add_argument("--write-workers", type=non_negative_int, default=1)
    produce.add_argument("--write-prefetch", type=optional_positive_int)
    produce.add_argument("--poll-interval", type=positive_int, default=30)
    produce.add_argument("--once", action="store_true")
    produce.add_argument("--reports-dir", type=Path)

    args = parser.parse_args(argv)
    if (
        args.command == "produce"
        and args.device not in {"cpu", "auto"}
        and not args.device.startswith("cuda:")
    ):
        parser.error("produce --device must be cpu, auto, or cuda:<index>")
    if args.command == "produce" and args.num_workers == 0:
        args.prefetch_factor = None
    if args.command == "produce" and args.write_workers == 0:
        args.write_prefetch = None
    return args


def _resource(args: argparse.Namespace) -> TranslationSpeechConfig:
    resource = translation_speech_config(args)
    return replace(resource, translation_filter=wmt19.Filter.MODEL_V2)


def _status_value(status: MaterializationStatus) -> dict[str, object]:
    return {
        "expected_samples": status.expected_samples,
        "completed_samples": status.completed_samples,
        "sealed": status.sealed,
    }


def _decision_value(status: DecisionStatus | None) -> dict[str, object] | None:
    if status is None:
        return None
    return {
        "total_samples": status.total_samples,
        "completed_samples": status.completed_samples,
        "counts": dict(status.counts),
    }


def status(args: argparse.Namespace) -> dict[str, object]:
    translation, speech = _resource(args).resources()
    speech_status = speech.status()
    decisions = None
    if speech_status.completed_samples:
        decisions = speech.quality_decisions(DEFAULT_QUALITY_PROFILE).status()
    return {
        "branch": args.branch,
        "translation": _status_value(translation.status()),
        "speech": _status_value(speech_status),
        "quality": _decision_value(decisions),
    }


def produce(args: argparse.Namespace) -> dict[str, object]:
    translation, speech = _resource(args).resources()
    decisions = speech.quality_decisions(DEFAULT_QUALITY_PROFILE)
    started = time.monotonic()
    events: list[dict[str, object]] = []
    iteration = 0

    while True:
        iteration += 1
        translation_status = translation.status()
        speech_status = speech.status()
        before = decisions.status() if speech_status.completed_samples else None
        requested = 0
        after = before
        while before is not None:
            available = (
                min(
                    speech_status.completed_samples,
                    before.total_samples,
                )
                - before.completed_samples
            )
            if available <= 0:
                break
            previous = before
            requested += available
            after = decisions.produce(
                device=args.device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                prefetch_factor=args.prefetch_factor,
                commit_samples=min(args.commit_samples, available),
                max_shard_samples=args.max_shard_samples,
                write_workers=args.write_workers,
                write_prefetch=args.write_prefetch,
            )
            if after.completed_samples <= previous.completed_samples:
                raise RuntimeError(
                    "speech-quality filtering made no progress: "
                    f"completed_samples stayed at {previous.completed_samples}."
                )
            before = after

        event = {
            "branch": args.branch,
            "iteration": iteration,
            "elapsed_seconds": time.monotonic() - started,
            "translation": _status_value(translation_status),
            "speech": _status_value(speech_status),
            "quality_before": _decision_value(before),
            "quality_after": _decision_value(after),
            "requested_samples": requested,
        }
        events.append(event)
        print(json.dumps(event, sort_keys=True), flush=True)

        quality_complete = (
            after is not None
            and after.completed_samples == after.total_samples
            and after.total_samples >= speech_status.completed_samples
        )
        if speech_status.sealed and quality_complete:
            break
        if args.once:
            break
        time.sleep(args.poll_interval)

    report = {
        "branch": args.branch,
        "elapsed_seconds": time.monotonic() - started,
        "iterations": iteration,
        "last_event": events[-1],
    }
    if args.reports_dir is not None:
        write_json(args.reports_dir / f"{args.branch}.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = status(args) if args.command == "status" else produce(args)
    print(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
