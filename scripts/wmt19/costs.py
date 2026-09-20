"""Publish and read WMT19 prompt costs independently of materialization.

Plans cover a fixed, ordered input prefix and carry the exact branch input and
estimator identities. Reading never loads a dataset or evaluates a prompt; it
waits with a finite deadline for the independent --follow producer on a miss.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scripts._argparse import positive_float, positive_int
from scripts._io import write_json


@dataclass
class PromptCostPlan:
    input_id: str
    identity: str
    values: tuple[int, ...]

    path: Path | None = None
    _refresh_lock: Any = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    _revision: tuple[int, int, int] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        return type(self), (self.input_id, self.identity, self.values, self.path)

    def get(self, index: int, *, timeout: float | None = None) -> int:
        if type(index) is not int or index < 0:
            raise IndexError(f"invalid cost index: {index!r}")
        wait = 30.0 if timeout is None else timeout
        if not math.isfinite(wait) or wait < 0:
            raise ValueError("cost wait timeout must be finite and non-negative")
        deadline = time.monotonic() + wait
        while index >= len(self.values):
            if self.path is not None:
                with self._refresh_lock:
                    stat = self.path.stat()
                    revision = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
                    if revision != self._revision:
                        published = read_costs(
                            self.path, input_id=self.input_id, estimator_id=self.identity
                        )
                        if published.values[: len(self.values)] != self.values:
                            raise ValueError(
                                "published WMT19 cost prefix changed; use a new input identity"
                            )
                        self.values = published.values
                        self._revision = revision
                if index < len(self.values):
                    break
            if self.path is None or time.monotonic() >= deadline:
                raise IndexError(
                    f"WMT19 cost index {index!r} is outside the published prefix "
                    f"of {len(self.values)} rows; extend it with scripts.wmt19.costs --follow."
                )
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
        return self.values[index]


def default_path(input_id: str) -> Path:
    """Locate workspace WMT plans in the shared cost cache."""
    from anydataset.cache import anydataset_cost_home

    digest = hashlib.sha256(input_id.encode()).hexdigest()
    return anydataset_cost_home() / "workspace-wmt19" / f"{digest}.json"


def read_costs(path: Path | None, *, input_id: str, estimator_id: str) -> PromptCostPlan:
    path = default_path(input_id) if path is None else path
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"WMT19 cost plan is missing: {path}. Run scripts.wmt19.costs first."
        ) from error
    if not isinstance(value, dict) or value.get("schema") != "workspace-wmt19-costs-v1":
        raise ValueError("unsupported WMT19 cost plan schema")
    if value.get("input_id") != input_id:
        raise ValueError("WMT19 cost plan input identity does not match this branch")
    identity, costs = value.get("estimator_id"), value.get("costs")
    if not isinstance(identity, str) or not identity:
        raise ValueError("WMT19 cost plan requires an estimator identity")
    if not isinstance(costs, list) or any(type(cost) is not int or cost <= 0 for cost in costs):
        raise ValueError("WMT19 cost plan requires positive integer costs")
    if identity != estimator_id:
        raise ValueError("WMT19 cost plan estimator identity does not match the producer")
    return PromptCostPlan(input_id, identity, tuple(costs), path)


def publish_costs(
    dataset: Any,
    estimator: Callable[[Any], int],
    *,
    input_id: str,
    estimator_id: str,
    output: Path,
    samples: int | None = None,
) -> PromptCostPlan:
    """Evaluate one fixed prefix, then atomically publish a complete plan."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(output.name + ".producer.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        count = len(dataset)
        if samples is not None:
            count = min(count, samples)
        existing = (
            read_costs(output, input_id=input_id, estimator_id=estimator_id)
            if output.exists()
            else None
        )
        values = [] if existing is None else list(existing.values)
        if len(values) > count:
            raise ValueError("cost production cannot shrink an already published input prefix")
        if existing is not None and len(values) == count:
            return existing
        for index in range(len(values), count):
            cost = estimator(dataset[index])
            if type(cost) is not int or cost <= 0:
                raise ValueError(f"invalid WMT19 prompt cost at row {index}: {cost!r}")
            values.append(cost)
            if (index + 1) % 10_000 == 0:
                print(json.dumps({"cost_samples": index + 1, "total": count}), flush=True)
        write_json(
            output,
            {
                "schema": "workspace-wmt19-costs-v1",
                "input_id": input_id,
                "estimator_id": estimator_id,
                "costs": values,
            },
        )
        return PromptCostPlan(input_id, estimator_id, tuple(values), output)


def main(argv: Sequence[str] | None = None) -> int:
    from anytrain.translation.qwen import QwenTranslationLoadOptions

    from scripts.wmt19._workspace import qwen_translation_estimator, speech_input
    from scripts.wmt19.translation import QwenPromptCost
    from scripts.wmt19.translation_speech import (
        add_translation_speech_arguments,
        translation_speech_config,
    )
    from zhuyin.datasets.wmt19 import wmt19
    from zhuyin.datasets.wmt19.translation import direction_for_branch, qwen_spec, translations

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="kind", required=True)
    translation = commands.add_parser("translation")
    translation.add_argument("--split", default="train")
    translation.add_argument("--branch", choices=("zh-en", "en-zh"), required=True)
    speech = commands.add_parser("speech")
    add_translation_speech_arguments(speech)
    for command in (translation, speech):
        command.add_argument("--output", type=Path)
        command.add_argument("--samples", type=positive_int)
        command.add_argument(
            "--follow", action="store_true", help="publish newly visible rows until stopped"
        )
        command.add_argument("--poll-interval", type=positive_float, default=5.0)
        command.add_argument("--cache-dir", type=Path)
        command.add_argument(
            "--local-files-only", action=argparse.BooleanOptionalAction, default=True
        )
    args = parser.parse_args(argv)
    if args.kind == "translation":
        direction = direction_for_branch(args.branch)
        dataset = wmt19.raw(split=args.split)
        input_id = (
            translations(split=args.split)
            .direction(
                source=direction.source_language,
                target=direction.target_language,
            )
            .qualified_id
        )
        estimator = QwenPromptCost(
            direction,
            qwen_translation_estimator(
                QwenTranslationLoadOptions(
                    cache_dir=args.cache_dir, local_files_only=args.local_files_only
                )
            ),
        )
        estimator_id = qwen_spec().semantic_id()
    else:
        _, resource = translation_speech_config(args).resources()
        estimator = resource.prompt_costs(
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
        estimator_id = estimator.identity
        input_id = resource.input_id
        dataset = speech_input(resource)
    output = args.output or default_path(input_id)
    try:
        while True:
            plan = publish_costs(
                dataset,
                estimator,
                input_id=input_id,
                estimator_id=estimator_id,
                output=output,
                samples=args.samples,
            )
            if not args.follow or (args.samples is not None and len(plan.values) >= args.samples):
                break
            time.sleep(args.poll_interval)
    finally:
        close = getattr(dataset, "close", None)
        if callable(close):
            close()
    print(json.dumps({"output": str(output), "samples": len(plan.values)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
