"""Produce one resumable language branch of the WMT19 translation resource."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from anydataset import Lang
from anydataset.provider import TranslationProviderFactory
from anydataset.types import Modality, Role, TextItem, TextMeta, TextView

from zhuyin.datasets.wmt19 import translations
from zhuyin.datasets.wmt19.translation import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_FRAGMENT_SAMPLES,
    DEFAULT_MAX_BATCH_MEMORY,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_MODEL_REVISION,
)
from zhuyin.env import context


@dataclass(frozen=True)
class QwenBackendFactory:
    cache_dir: Path | None
    local_files_only: bool

    def __call__(self, device: str) -> QwenBackend:
        torch = importlib.import_module("torch")
        translation = importlib.import_module("anytrain.translation.qwen")
        options: dict[str, object] = {
            "device": device,
            "dtype": torch.bfloat16,
            "local_files_only": self.local_files_only,
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        }
        if self.cache_dir is not None:
            options["cache_dir"] = str(self.cache_dir)
        return QwenBackend(
            translation.QwenTranslator.from_pretrained(
                DEFAULT_MODEL,
                revision=DEFAULT_MODEL_REVISION,
                **options,
            )
        )


@dataclass(frozen=True)
class QwenBackend:
    translator: Any

    def translate(
        self,
        texts: Sequence[str],
        source_languages: Sequence[Lang],
        target_languages: Sequence[Lang],
    ) -> Sequence[str]:
        return self.translator.translate(
            texts,
            tuple(language.value for language in source_languages),
            tuple(language.value for language in target_languages),
        )


@dataclass
class QwenPromptCost:
    source_role: Role
    source_language: Lang
    target_language: Lang
    cache_dir: Path | None
    local_files_only: bool
    _tokenizer: Any = field(default=None, init=False, repr=False)

    def __call__(self, row: Any) -> int:
        translation = importlib.import_module("anytrain.translation.qwen")
        text = self._text(row)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"WMT19 {self.source_role.value} text must be non-empty."
            )
        tokenizer = self._load_tokenizer()
        prompt = translation.translation_prompt(
            text,
            source_language=self.source_language.value,
            target_language=self.target_language.value,
            tokenizer=tokenizer,
        )
        return _token_count(tokenizer, prompt) + DEFAULT_MAX_NEW_TOKENS

    def _text(self, row: Any) -> object:
        if not isinstance(row, Mapping):
            raise TypeError("WMT19 cost row must be a mapping.")
        item = row.get((self.source_role, Modality.TEXT))
        if isinstance(item, TextItem):
            language = item.meta.get(TextMeta.LANG)
            if language is not self.source_language:
                raise ValueError(
                    f"WMT19 {self.source_role.value} text must declare "
                    f"{self.source_language.value}."
                )
            return item.views.get(TextView.TEXT)
        values = row.get("translation")
        if not isinstance(values, Mapping):
            raise TypeError("WMT19 raw cost row requires a translation mapping.")
        return values.get(self.source_language.value)

    def _load_tokenizer(self) -> Any:
        if self._tokenizer is None:
            transformers = importlib.import_module("transformers")
            options: dict[str, object] = {
                "local_files_only": self.local_files_only,
                "revision": DEFAULT_MODEL_REVISION,
            }
            if self.cache_dir is not None:
                options["cache_dir"] = str(self.cache_dir)
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                DEFAULT_MODEL,
                **options,
            )
        return self._tokenizer


@dataclass
class QwenOutputTokens:
    target_role: Role
    target_language: Lang
    cache_dir: Path | None
    local_files_only: bool
    _tokenizer: Any = field(default=None, init=False, repr=False)

    def __call__(self, sample: Any) -> int:
        if not isinstance(sample, Mapping):
            raise TypeError("WMT19 translation output must be a mapping.")
        item = sample.get((self.target_role, Modality.TEXT))
        if not isinstance(item, TextItem):
            raise TypeError(
                f"WMT19 {self.target_role.value} output must contain text."
            )
        language = item.meta.get(TextMeta.LANG)
        if language is not self.target_language:
            raise ValueError(
                f"WMT19 {self.target_role.value} output must declare "
                f"{self.target_language.value}."
            )
        text = item.views.get(TextView.TEXT)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"WMT19 {self.target_role.value} output text must be non-empty."
            )
        return _token_count(self._load_tokenizer(), text)

    def _load_tokenizer(self) -> Any:
        if self._tokenizer is None:
            transformers = importlib.import_module("transformers")
            options: dict[str, object] = {
                "local_files_only": self.local_files_only,
                "revision": DEFAULT_MODEL_REVISION,
            }
            if self.cache_dir is not None:
                options["cache_dir"] = str(self.cache_dir)
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                DEFAULT_MODEL,
                **options,
            )
        return self._tokenizer


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        resource = translations(
            root=args.root,
            staging_dir=args.staging_dir,
            split=args.split,
        )
        if args.status:
            print(json.dumps(_status_report(resource.status()), indent=2, sort_keys=True))
            return
        source = resource.bind(
            TranslationProviderFactory(
                QwenBackendFactory(args.cache_dir, args.local_files_only)
            ),
            costs=_costs(args),
            cost_name="prompt_token_budget",
            work_metrics=_work_metrics(args),
            max_batch_memory=args.max_batch_memory,
            batch_size=args.batch_size,
            fragment_samples=args.fragment_samples,
            num_workers=args.num_workers,
            write_workers=args.write_workers,
        )
        branch = source.branch(args.branch)
        before = branch.status()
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
                device=args.device,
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
            _write_json(args.report, report)
        print(json.dumps(report, indent=2, sort_keys=True))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=("zh-en", "en-zh"), required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", default="train")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--batch-size", type=_positive_int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--max-batch-memory",
        type=_positive_int,
        default=DEFAULT_MAX_BATCH_MEMORY,
    )
    parser.add_argument(
        "--fragment-samples",
        type=_positive_int,
        default=DEFAULT_FRAGMENT_SAMPLES,
    )
    parser.add_argument("--write-workers", type=_non_negative_int, default=1)
    parser.add_argument("--num-workers", type=_non_negative_int, default=0)
    parser.add_argument("--max-new-samples", type=_positive_int)
    args = parser.parse_args(argv)
    if not args.device.startswith("cuda:") and not args.status:
        parser.error("production requires a cuda device")
    if args.root is not None and args.root == args.staging_dir:
        parser.error("root and staging-dir must be distinct")
    return args


def _costs(args: argparse.Namespace) -> dict[str, QwenPromptCost]:
    return {
        "zh-en": QwenPromptCost(
            Role.SOURCE,
            Lang.ZH,
            Lang.EN,
            args.cache_dir,
            args.local_files_only,
        ),
        "en-zh": QwenPromptCost(
            Role.TARGET,
            Lang.EN,
            Lang.ZH,
            args.cache_dir,
            args.local_files_only,
        ),
    }


def _work_metrics(
    args: argparse.Namespace,
) -> dict[str, dict[str, QwenOutputTokens]]:
    return {
        "zh-en": {
            "target_tokens": QwenOutputTokens(
                Role.TARGET,
                Lang.EN,
                args.cache_dir,
                args.local_files_only,
            )
        },
        "en-zh": {
            "target_tokens": QwenOutputTokens(
                Role.SOURCE,
                Lang.ZH,
                args.cache_dir,
                args.local_files_only,
            )
        },
    }


def _token_count(tokenizer: Any, text: str) -> int:
    encoded = tokenizer(text, add_special_tokens=True)
    if not isinstance(encoded, Mapping):
        raise TypeError("Qwen tokenizer output must be a mapping.")
    input_ids = encoded.get("input_ids")
    if not isinstance(input_ids, Sequence) or isinstance(input_ids, (str, bytes)):
        raise TypeError("Qwen tokenizer input_ids must be a sequence.")
    return len(input_ids)


def _new_sample_limit(
    *,
    expected: int,
    completed: int,
    requested: int | None,
) -> int:
    remaining = max(0, expected - completed)
    return remaining if requested is None else min(remaining, requested)


def _status_report(statuses: Mapping[str, Any]) -> dict[str, object]:
    return {
        "branches": {
            name: _status_value(status) for name, status in statuses.items()
        }
    }


def _status_value(status: Any) -> dict[str, object]:
    return {
        "expected_samples": status.expected_samples,
        "completed_samples": status.completed_samples,
        "sealed": status.sealed,
    }


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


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


if __name__ == "__main__":
    main()
