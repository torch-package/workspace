"""Inspect or produce the pinned bidirectional WMT19 translation resource."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import Protocol as TypingProtocol

from anydataset.provider import TranslationProviderFactory
from anydataset.runtime import resolve_devices
from anydataset.store import MaterializationStatus
from anydataset.types import Modality, TextItem, TextMeta, TextView
from anytrain.translation.qwen import QwenTranslationLoadOptions

from scripts._argparse import non_negative_int, positive_int
from scripts._io import write_json
from scripts.wmt19._workspace import (
    qwen_translation_estimator,
    qwen_translation_factory,
)
from scripts.wmt19.costs import read_costs
from zhuyin.datasets.wmt19 import translations
from zhuyin.datasets.wmt19.translation import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_FRAGMENT_SAMPLES,
    DEFAULT_MAX_BATCH_MEMORY,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_MODEL_REVISION,
    DIRECTIONS,
    Direction,
    direction_for_branch,
    qwen_spec,
)


class QwenTranslationTokenEstimator(TypingProtocol):
    def planned_tokens(
        self,
        text: str,
        *,
        source_language: str,
        target_language: str,
    ) -> int: ...

    def decoded_target_tokens(self, text: str) -> int: ...


@dataclass
class QwenPromptCost:
    """Read one lightweight WMT row and delegate exact planning to AnyTrain."""

    direction: Direction
    estimator: QwenTranslationTokenEstimator

    def __call__(self, row: Any) -> int:
        text = self._text(row)
        return self.estimator.planned_tokens(
            text,
            source_language=self.direction.source_language.value,
            target_language=self.direction.target_language.value,
        )

    def _text(self, row: Any) -> str:
        if not isinstance(row, Mapping):
            raise TypeError("WMT19 cost row must be a mapping.")
        item = row.get((self.direction.source_role, Modality.TEXT))
        if isinstance(item, TextItem):
            language = item.meta.get(TextMeta.LANG)
            if language is not self.direction.source_language:
                raise ValueError(
                    f"WMT19 {self.direction.source_role.value} text must declare "
                    f"{self.direction.source_language.value}."
                )
            value = item.views.get(TextView.TEXT)
        else:
            values = row.get("translation")
            if not isinstance(values, Mapping):
                raise TypeError("WMT19 raw cost row requires a translation mapping.")
            value = values.get(self.direction.source_language.value)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"WMT19 {self.direction.source_role.value} text must be non-empty.")
        return value


@dataclass
class QwenDecodedTargetTokens:
    """Count a decoded-text token proxy through the same AnyTrain estimator."""

    direction: Direction
    estimator: QwenTranslationTokenEstimator

    def __call__(self, sample: Any) -> int:
        if not isinstance(sample, Mapping):
            raise TypeError("WMT19 translation output must be a mapping.")
        item = sample.get((self.direction.target_role, Modality.TEXT))
        if not isinstance(item, TextItem):
            raise TypeError(f"WMT19 {self.direction.target_role.value} output must contain text.")
        language = item.meta.get(TextMeta.LANG)
        if language is not self.direction.target_language:
            raise ValueError(
                f"WMT19 {self.direction.target_role.value} output must declare "
                f"{self.direction.target_language.value}."
            )
        text = item.views.get(TextView.TEXT)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"WMT19 {self.direction.target_role.value} output text must be non-empty."
            )
        return self.estimator.decoded_target_tokens(text)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    resource = translations(
        root=args.root,
        staging_dir=args.staging_dir,
        split=args.split,
    )
    if args.command == "status":
        print(json.dumps(_status_report(resource.status()), indent=2, sort_keys=True))
        return

    load_options = QwenTranslationLoadOptions(
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    devices = resolve_devices(args.device)
    direction = direction_for_branch(args.branch)
    source = resource.bind(
        TranslationProviderFactory(qwen_translation_factory(load_options)),
        costs={args.branch: read_costs(
            args.costs_file,
            input_id=resource.direction(
                source=direction.source_language,
                target=direction.target_language,
            ).qualified_id,
            estimator_id=qwen_spec().semantic_id(),
        )},
        cost_name="prompt_token_budget",
        work_metrics=_work_metrics(load_options),
        max_batch_memory=args.max_batch_memory,
        batch_size=args.batch_size,
        fragment_samples=args.fragment_samples,
        num_workers=args.num_workers,
        write_workers=args.write_workers,
    )
    branch = source.branch(args.branch)
    before = branch.production_status()
    if before.expected_samples is None:
        raise RuntimeError("WMT19 translation source has no fixed sample count.")
    max_new_samples = _new_sample_limit(
        expected=before.expected_samples,
        completed=before.completed_samples,
        requested=args.max_new_samples,
    )
    started = time.monotonic()
    status = (
        before
        if max_new_samples == 0
        else branch.produce(
            device=devices,
            max_new_samples=max_new_samples,
        )
    )
    elapsed = time.monotonic() - started
    statuses = source.status()
    if statuses and all(value.sealed for value in statuses.values()):
        source.seal()
    report = {
        "branch": args.branch,
        "device": args.device,
        "elapsed_seconds": elapsed,
        "before": _status_value(before),
        "after": _status_value(status),
        "source": _status_report(statuses),
        "config": {
            "batch_size": args.batch_size,
            "fragment_samples": args.fragment_samples,
            "max_batch_memory": args.max_batch_memory,
            "max_new_samples": max_new_samples,
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            "model": DEFAULT_MODEL,
            "model_revision": DEFAULT_MODEL_REVISION,
            "split": args.split,
        },
    }
    if args.report is not None:
        write_json(args.report, report)
    print(json.dumps(report, indent=2, sort_keys=True))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    status = subparsers.add_parser("status", help="inspect durable branch status")
    _resource_arguments(status)

    produce = subparsers.add_parser("produce", help="produce one translation direction")
    _resource_arguments(produce)
    produce.add_argument("--branch", choices=_branch_ids(), required=True)
    produce.add_argument("--report", type=Path)
    produce.add_argument("--costs-file", type=Path, help="plan published by scripts.wmt19.costs translation")
    produce.add_argument("--device", default="auto")
    produce.add_argument("--cache-dir", type=Path)
    produce.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    produce.add_argument("--batch-size", type=positive_int, default=DEFAULT_BATCH_SIZE)
    produce.add_argument(
        "--max-batch-memory",
        type=positive_int,
        default=DEFAULT_MAX_BATCH_MEMORY,
    )
    produce.add_argument(
        "--fragment-samples",
        type=positive_int,
        default=DEFAULT_FRAGMENT_SAMPLES,
    )
    produce.add_argument("--write-workers", type=non_negative_int, default=1)
    produce.add_argument("--num-workers", type=non_negative_int, default=0)
    produce.add_argument("--max-new-samples", type=positive_int)

    args = parser.parse_args(argv)
    if args.command == "produce" and args.device != "auto" and not _cuda_device(args.device):
        parser.error("production requires auto or a cuda:<index> device")
    if args.root is not None and args.root == args.staging_dir:
        parser.error("root and staging-dir must be distinct")
    return args


def _resource_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path)
    parser.add_argument("--staging-dir", type=Path)
    parser.add_argument("--split", default="train")


def prompt_estimators(
    load_options: QwenTranslationLoadOptions,
) -> dict[str, QwenPromptCost]:
    return {
        direction.branch_id: QwenPromptCost(
            direction,
            qwen_translation_estimator(load_options),
        )
        for direction in DIRECTIONS
    }


def _work_metrics(
    load_options: QwenTranslationLoadOptions,
) -> dict[str, dict[str, QwenDecodedTargetTokens]]:
    # The persisted key stays unchanged while the running legacy store is open.
    return {
        direction.branch_id: {
            "target_tokens": QwenDecodedTargetTokens(
                direction,
                qwen_translation_estimator(load_options),
            )
        }
        for direction in DIRECTIONS
    }


def _new_sample_limit(
    *,
    expected: int,
    completed: int,
    requested: int | None,
) -> int:
    remaining = max(0, expected - completed)
    return remaining if requested is None else min(remaining, requested)


def _status_report(
    statuses: Mapping[str, MaterializationStatus],
) -> dict[str, object]:
    return {"branches": {name: _status_value(status) for name, status in statuses.items()}}


def _status_value(status: MaterializationStatus) -> dict[str, object]:
    return {
        "expected_samples": status.expected_samples,
        "completed_samples": status.completed_samples,
        "sealed": status.sealed,
    }


def _branch_ids() -> tuple[str, ...]:
    return tuple(direction.branch_id for direction in DIRECTIONS)


def _cuda_device(value: str) -> bool:
    prefix = "cuda:"
    return value.startswith(prefix) and value.removeprefix(prefix).isdecimal()


if __name__ == "__main__":
    main()
