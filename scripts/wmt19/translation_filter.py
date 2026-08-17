"""Follow growing WMT19 translation branches with model-v2 decisions."""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from anydataset import Lang
from anydataset.dataset import LiveMapStyleABC, MapStyleABC, SampleIdentity
from anydataset.filter import DecisionStatus, DecisionView, FilterFactory
from anydataset.runtime import resolve_devices
from anydataset.store import MaterializationStatus
from anydataset.types import Modality, Role, Sample, TextItem, TextMeta, TextView

from scripts._argparse import non_negative_int, optional_positive_int, positive_float, positive_int
from zhuyin.datasets.wmt19 import translations, wmt19
from zhuyin.datasets.wmt19._filter_policy import DEFAULT_DECISION_PERMISSIONS
from zhuyin.datasets.wmt19.translation import (
    DEFAULT_FRAGMENT_SAMPLES,
    DIRECTIONS,
    Direction,
    WMT19TranslationDirection,
    direction_for_branch,
)


def _log(event: str, **fields: object) -> None:
    payload = {
        "event": event,
        "pid": os.getpid(),
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **fields,
    }
    print(
        "[wmt19-filter] " + json.dumps(payload, sort_keys=True, default=str),
        file=sys.stderr,
        flush=True,
    )


def _enable_traceback_dump() -> None:
    raw_interval = os.environ.get("WMT19_FILTER_TRACEBACK_INTERVAL")
    if not raw_interval:
        return
    interval = float(raw_interval)
    if interval <= 0:
        raise ValueError("WMT19_FILTER_TRACEBACK_INTERVAL must be positive.")
    faulthandler.enable()
    faulthandler.dump_traceback_later(interval, repeat=True)
    _log("traceback_dump_enabled", interval_seconds=interval)


def main(argv: Sequence[str] | None = None) -> None:
    _enable_traceback_dump()
    _log("main_start", argv=list(sys.argv[1:] if argv is None else argv))
    args = parse_args(argv)
    _log(
        "arguments_parsed",
        command=args.command,
        branch=getattr(args, "branch", None),
        root=getattr(args, "root", None),
        split=getattr(args, "split", None),
    )
    _log("resource_construct_start")
    resource = translations(
        root=args.root,
        staging_dir=args.staging_dir,
        split=args.split,
        filter=None,
    )
    _log("resource_construct_done")
    selected = _selected_directions(args.branch)
    _log("directions_selected", branches=[item.branch_id for item in selected])
    directions = {
        item.branch_id: resource.direction(
            source=item.source_language,
            target=item.target_language,
        )
        for item in selected
    }
    _log("directions_bound", branches=sorted(directions))
    if args.command == "produce":
        _log("dispatch_produce", branch=args.branch)
        _produce(directions[args.branch], args)
    elif args.command == "status":
        _log("dispatch_status", branch=args.branch)
        _status(directions)
    elif args.command == "read":
        _log("dispatch_read", branch=args.branch)
        _read(directions, args)
    else:
        raise AssertionError(f"unhandled command: {args.command!r}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    produce = subparsers.add_parser("produce", help="follow one growing branch")
    _resource_arguments(produce)
    produce.add_argument(
        "--branch",
        choices=_branch_ids(),
        required=True,
    )
    produce.add_argument("--device", default="auto")
    produce.add_argument("--batch-size", type=positive_int, default=64)
    produce.add_argument("--commit-samples", type=positive_int, default=1024)
    produce.add_argument(
        "--max-shard-samples",
        type=positive_int,
        default=100_000,
    )
    produce.add_argument("--num-workers", type=non_negative_int, default=0)
    produce.add_argument("--prefetch-factor", type=optional_positive_int)
    produce.add_argument("--write-workers", type=non_negative_int, default=1)
    produce.add_argument("--write-prefetch", type=optional_positive_int)
    produce.add_argument("--poll-interval", type=positive_float, default=30.0)
    produce.add_argument("--once", action="store_true")

    status = subparsers.add_parser("status", help="inspect durable coverage")
    _resource_arguments(status)
    status.add_argument(
        "--branch",
        choices=(*_branch_ids(), "both"),
        default="both",
    )

    read = subparsers.add_parser("read", help="inspect growing accepted rows")
    _resource_arguments(read)
    read.add_argument(
        "--branch",
        choices=(*_branch_ids(), "both"),
        default="both",
    )
    read.add_argument("--samples", type=positive_int, default=2)
    read.add_argument("--timeout", type=positive_float, default=3600.0)
    read.add_argument("--poll-interval", type=positive_float, default=30.0)
    read.add_argument(
        "--raw",
        action="store_true",
        help="read committed translation rows without model-v2 decisions",
    )

    args = parser.parse_args(argv)
    if args.command == "produce" and not _valid_device(args.device):
        parser.error("produce --device must be auto, cpu, or cuda:<index>")
    if args.root is not None and args.root == args.staging_dir:
        parser.error("root and staging-dir must be distinct")
    return args


def _resource_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path)
    parser.add_argument("--staging-dir", type=Path)
    parser.add_argument("--split", default="train")


def _produce(
    direction: WMT19TranslationDirection,
    args: argparse.Namespace,
) -> None:
    _log("produce_start", branch=direction.branch_id)
    _log("stage_resolve_start", branch=direction.branch_id)
    stage = _stage()
    _log("stage_resolve_done", branch=direction.branch_id, stage=stage.key)
    _log("device_resolve_start", branch=direction.branch_id, requested=args.device)
    devices = resolve_devices(args.device)
    _log("device_resolve_done", branch=direction.branch_id, devices=devices)
    _log("decision_bind_start", branch=direction.branch_id)
    decisions = _decisions(
        direction,
        stage=stage,
        factory=stage.rule.factory,
    )
    _log("decision_bind_done", branch=direction.branch_id)
    started = time.monotonic()
    iteration = 0
    while True:
        iteration += 1
        _log("source_status_start", branch=direction.branch_id, iteration=iteration)
        upstream = direction.status()
        _log(
            "source_status_done",
            branch=direction.branch_id,
            iteration=iteration,
            completed_samples=upstream.completed_samples,
            expected_samples=upstream.expected_samples,
            sealed=upstream.sealed,
        )
        _log("decision_status_start", branch=direction.branch_id, iteration=iteration)
        before = decisions.status()
        _log(
            "decision_status_done",
            branch=direction.branch_id,
            iteration=iteration,
            completed_samples=before.completed_samples,
            total_samples=before.total_samples,
        )
        if before.completed_samples < upstream.completed_samples:
            _log(
                "decision_produce_start",
                branch=direction.branch_id,
                iteration=iteration,
                device=devices,
            )
            after = decisions.produce(
                device=devices,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                prefetch_factor=args.prefetch_factor,
                commit_samples=args.commit_samples,
                max_shard_samples=args.max_shard_samples,
                write_workers=args.write_workers,
                write_prefetch=args.write_prefetch,
            )
            _log(
                "decision_produce_done",
                branch=direction.branch_id,
                iteration=iteration,
                completed_samples=after.completed_samples,
                total_samples=after.total_samples,
            )
        else:
            after = before
            _log(
                "decision_produce_skipped",
                branch=direction.branch_id,
                iteration=iteration,
                reason="decision_prefix_covers_source",
            )

        event = {
            "branch": direction.branch_id,
            "elapsed_seconds": time.monotonic() - started,
            "iteration": iteration,
            "source": _materialization_status(upstream),
            "before": _decision_status(before),
            "after": _decision_status(after),
        }
        print(json.dumps(event, sort_keys=True), flush=True)

        if upstream.sealed and _complete(after):
            return
        if args.once:
            return
        if _complete(after):
            time.sleep(args.poll_interval)


def _status(
    directions: Mapping[str, WMT19TranslationDirection],
) -> None:
    report = {
        branch: {
            "source": _materialization_status(direction.status()),
            "decisions": _decision_status(_decisions(direction).status()),
        }
        for branch, direction in directions.items()
    }
    print(json.dumps({"branches": report}, indent=2, sort_keys=True))


def _read(
    directions: Mapping[str, WMT19TranslationDirection],
    args: argparse.Namespace,
) -> None:
    readers: dict[str, LiveMapStyleABC] = {}
    try:
        for branch, direction in directions.items():
            reader = direction.open_live if args.raw else _decisions(direction).open_live
            readers[branch] = reader(
                timeout=args.timeout,
                poll_interval=min(args.poll_interval, 1.0),
            )
        initial = {branch: len(reader) for branch, reader in readers.items()}
        print(
            json.dumps(
                {
                    "event": "opened",
                    "initial_samples": initial,
                    "raw": args.raw,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        opened_at = time.monotonic()
        for reader in readers.values():
            reader.wait_until(args.samples, timeout=args.timeout)
        report = {
            branch: {
                "initial_samples": initial[branch],
                "visible_samples": len(reader),
                "sealed": reader.sealed,
                "samples": [
                    _sample_summary(reader, index)
                    for index in range(args.samples)
                ],
            }
            for branch, reader in readers.items()
        }
        print(
            json.dumps(
                {
                    "branches": report,
                    "wait_seconds": time.monotonic() - opened_at,
                },
                indent=2,
                sort_keys=True,
            )
        )
    finally:
        for reader in readers.values():
            _close(reader)


def _stage() -> wmt19.Stage:
    resolved = wmt19.policy(wmt19.Filter.MODEL_V2)
    if len(resolved.stages) != 1:
        raise RuntimeError(
            "live translation filtering requires a single-stage policy until "
            "a shared multi-stage watermark contract is available."
        )
    return resolved.stages[0]


def _decisions(
    direction: WMT19TranslationDirection,
    *,
    stage: wmt19.Stage | None = None,
    factory: FilterFactory | None = None,
) -> DecisionView:
    selected = _stage() if stage is None else stage
    return selected.bind(
        dataset_factory=direction.open_live,
        max_new_samples=DEFAULT_FRAGMENT_SAMPLES,
        input_id=None,
        factory=factory,
        permissions=DEFAULT_DECISION_PERMISSIONS,
    )


def _sample_summary(dataset: MapStyleABC, index: int) -> dict[str, object]:
    if not isinstance(dataset, SampleIdentity):
        raise TypeError("translation decision reader must provide sample_id().")
    sample = dataset[index]
    identity = cast(SampleIdentity, dataset)
    return {
        "sample_id": identity.sample_id(index),
        "source": _text_summary(sample, Role.SOURCE),
        "target": _text_summary(sample, Role.TARGET),
    }


def _text_summary(sample: Sample, role: Role) -> dict[str, object]:
    item = sample.get((role, Modality.TEXT))
    if not isinstance(item, TextItem):
        raise TypeError(f"translation sample is missing {role.value} text.")
    text = item.views.get(TextView.TEXT)
    language = item.meta.get(TextMeta.LANG)
    if not isinstance(text, str):
        raise TypeError(f"translation {role.value} text must be a string.")
    if not isinstance(language, Lang):
        raise TypeError(f"translation {role.value} text must declare its language.")
    return {"characters": len(text), "language": language.value}


def _selected_directions(value: str) -> tuple[Direction, ...]:
    return DIRECTIONS if value == "both" else (direction_for_branch(value),)


def _branch_ids() -> tuple[str, ...]:
    return tuple(item.branch_id for item in DIRECTIONS)


def _valid_device(value: str) -> bool:
    if value in {"auto", "cpu"}:
        return True
    prefix = "cuda:"
    return value.startswith(prefix) and value.removeprefix(prefix).isdecimal()


def _materialization_status(status: MaterializationStatus) -> dict[str, object]:
    return {
        "completed_samples": status.completed_samples,
        "expected_samples": status.expected_samples,
        "sealed": status.sealed,
    }


def _decision_status(status: DecisionStatus) -> dict[str, object]:
    return {
        "completed_samples": status.completed_samples,
        "expected_samples": status.total_samples,
        "complete": _complete(status),
    }


def _complete(status: DecisionStatus) -> bool:
    return status.completed_samples == status.total_samples


def _close(value: object) -> None:
    close = getattr(value, "close", None)
    if callable(close):
        close()
if __name__ == "__main__":
    main()
