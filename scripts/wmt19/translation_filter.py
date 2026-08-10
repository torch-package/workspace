"""Follow growing WMT19 translation branches with model-v2 decisions."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from anydataset import Lang
from anydataset.dataset import MapStyleABC, SampleIdentity
from anydataset.types import Modality, Role, Sample, TextItem, TextMeta, TextView

from zhuyin.datasets.wmt19 import translations, wmt19
from zhuyin.datasets.wmt19.translation import (
    DEFAULT_FRAGMENT_SAMPLES,
    WMT19TranslationLanguage,
)
from zhuyin.env import context

_BRANCHES = ("zh-en", "en-zh")


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        resource = translations(
            root=args.root,
            staging_dir=args.staging_dir,
            split=args.split,
            filter=None,
        )
        languages = {
            branch: resource.language(_target_language(branch))
            for branch in _selected_branches(args.branch)
        }
        if args.command == "produce":
            _produce(languages[args.branch], args)
        elif args.command == "status":
            _status(languages, args)
        elif args.command == "read":
            _read(languages, args)
        else:
            raise AssertionError(f"unhandled command: {args.command!r}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("produce", "status", "read"))
    parser.add_argument(
        "--branch",
        choices=(*_BRANCHES, "both"),
        default="both",
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--staging-dir", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=_positive_int, default=64)
    parser.add_argument(
        "--decision-window",
        type=_positive_int,
        default=DEFAULT_FRAGMENT_SAMPLES,
    )
    parser.add_argument("--commit-samples", type=_positive_int, default=1024)
    parser.add_argument("--max-shard-samples", type=_positive_int, default=100_000)
    parser.add_argument("--num-workers", type=_non_negative_int, default=0)
    parser.add_argument("--prefetch-factor", type=_optional_positive_int)
    parser.add_argument("--write-workers", type=_non_negative_int, default=1)
    parser.add_argument("--write-prefetch", type=_optional_positive_int)
    parser.add_argument("--poll-interval", type=_positive_float, default=30.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--samples", type=_positive_int, default=2)
    parser.add_argument("--timeout", type=_positive_float, default=3600.0)
    args = parser.parse_args(argv)
    if args.command == "produce" and args.branch == "both":
        parser.error("produce requires one explicit --branch")
    if args.command == "produce" and not _valid_device(args.device):
        parser.error("produce --device must be cpu or cuda:<index>")
    if args.root is not None and args.root == args.staging_dir:
        parser.error("root and staging-dir must be distinct")
    return args


def _produce(
    language: WMT19TranslationLanguage,
    args: argparse.Namespace,
) -> None:
    decisions = _decisions(language, args.decision_window)
    started = time.monotonic()
    iteration = 0
    while True:
        iteration += 1
        upstream = language.status()
        before = decisions.status()
        if before.completed_samples > upstream.completed_samples:
            raise RuntimeError(
                "translation decisions exceed their branch coverage: "
                f"{before.completed_samples} > {upstream.completed_samples}."
            )
        if before.completed_samples < upstream.completed_samples:
            after = decisions.produce(
                device=args.device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                prefetch_factor=args.prefetch_factor,
                commit_samples=args.commit_samples,
                max_shard_samples=args.max_shard_samples,
                write_workers=args.write_workers,
                write_prefetch=args.write_prefetch,
            )
        else:
            after = before

        event = {
            "branch": language.branch_id,
            "elapsed_seconds": time.monotonic() - started,
            "iteration": iteration,
            "source": _materialization_status(upstream),
            "before": _decision_status(before),
            "after": _decision_status(after),
        }
        print(json.dumps(event, sort_keys=True), flush=True)

        if upstream.sealed and after.complete:
            return
        if args.once:
            return
        if after.complete:
            time.sleep(args.poll_interval)


def _status(
    languages: Mapping[str, WMT19TranslationLanguage],
    args: argparse.Namespace,
) -> None:
    report = {
        branch: {
            "source": _materialization_status(language.status()),
            "decisions": _decision_status(
                _decisions(language, args.decision_window).status()
            ),
        }
        for branch, language in languages.items()
    }
    print(json.dumps({"branches": report}, indent=2, sort_keys=True))


def _read(
    languages: Mapping[str, WMT19TranslationLanguage],
    args: argparse.Namespace,
) -> None:
    readers: dict[str, Any] = {}
    try:
        for branch, language in languages.items():
            readers[branch] = _decisions(
                language,
                args.decision_window,
            ).open_live(
                timeout=args.timeout,
                poll_interval=min(args.poll_interval, 1.0),
            )
        initial = {branch: len(reader) for branch, reader in readers.items()}
        print(
            json.dumps(
                {"event": "opened", "initial_samples": initial},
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


def _decisions(language: WMT19TranslationLanguage, max_new_samples: int):
    return wmt19.filter_rule(wmt19.Filter.MODEL_V2).bind(
        dataset_factory=language.open_live,
        labels=wmt19.DEFAULT_FILTER_LABEL,
        metrics=True,
        max_new_samples=max_new_samples,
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


def _selected_branches(value: str) -> tuple[str, ...]:
    return _BRANCHES if value == "both" else (value,)


def _target_language(branch: str) -> Lang:
    if branch == "zh-en":
        return Lang.EN
    if branch == "en-zh":
        return Lang.ZH
    raise ValueError(f"unsupported translation branch: {branch!r}")


def _valid_device(value: str) -> bool:
    if value == "cpu":
        return True
    prefix = "cuda:"
    return value.startswith(prefix) and value.removeprefix(prefix).isdecimal()


def _materialization_status(status: Any) -> dict[str, object]:
    return {
        "completed_samples": status.completed_samples,
        "expected_samples": status.expected_samples,
        "sealed": status.sealed,
    }


def _decision_status(status: Any) -> dict[str, object]:
    return {
        "completed_samples": status.completed_samples,
        "expected_samples": status.expected_samples,
        "complete": status.complete,
    }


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


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


if __name__ == "__main__":
    main()
