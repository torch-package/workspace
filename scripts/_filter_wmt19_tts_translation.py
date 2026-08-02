"""Apply text-translation quality filtering to the prepared WMT19 TTS store.

The script consumes the MOSS-TTS waveform view, builds cached
translation-quality partitions, writes audit metrics and summary reports, and
leaves synthesis artifacts untouched.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

if __package__:
    from ._wmt19_tts_io import preview_metrics, write_json, write_metrics_jsonl
    from ._wmt19_tts_store import StoreFactory, resolve_root
else:
    from _wmt19_tts_io import preview_metrics, write_json, write_metrics_jsonl
    from _wmt19_tts_store import StoreFactory, resolve_root
from anydataset import FilterRule
from anydataset.quality.translation import TranslationQuality, TranslationQualityProfile
from anydataset.types import Lang

from zhuyin.env import context


@dataclass(frozen=True)
class TranslationFilterConfig:
    root: Path
    root_explicit: bool
    reports_dir: Path
    split: str
    source_lang: str
    target_lang: str
    filter_rule_name: str
    filter_device: str
    selected_labels: tuple[str, ...]
    batch_size: int
    num_workers: int
    read_prefetch: int | None
    write_workers: int
    write_prefetch: int | None
    filter_commit_samples: int
    max_shard_samples: int
    preview_metrics: int
    quality_factory: TranslationQualityFactory


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        config = config_from_args(args)
        configure_env(config)
        config.reports_dir.mkdir(parents=True, exist_ok=True)

        started_at = time.perf_counter()
        filter_summary = apply_translation_filter(config)
        summary = {
            "config": run_config(config),
            "filter": filter_summary,
            "seconds": time.perf_counter() - started_at,
        }
        write_json(config.reports_dir / "translation_filter_summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def apply_translation_filter(config: TranslationFilterConfig) -> dict[str, Any]:
    dataset_factory = StoreFactory(
        config.root if config.root_explicit else None,
        config.split,
    )
    rule = FilterRule(config.filter_rule_name, config.quality_factory)
    start = time.perf_counter()
    result, observability = apply_rule_with_observability(
        rule,
        dataset_factory=dataset_factory,
        metrics=True,
        device=config.filter_device,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        prefetch_factor=config.read_prefetch,
        commit_samples=config.filter_commit_samples,
        max_shard_samples=config.max_shard_samples,
        write_workers=config.write_workers,
        write_prefetch=config.write_prefetch,
    )
    metrics_report = config.reports_dir / "translation_quality_metrics.jsonl"
    write_metrics_jsonl(metrics_report, result.iter_metrics())
    return {
        "seconds": time.perf_counter() - start,
        "elapsed_seconds": observability["elapsed_seconds"],
        "base_count": observability["base_count"],
        "samples_per_second": observability["samples_per_second"],
        "counts": dict(result.counts),
        "labels": list(result.labels),
        "selected_labels": list(config.selected_labels),
        "selected_count": sum(
            result.counts.get(label, 0) for label in config.selected_labels
        ),
        "cache_path": str(result.cache_path),
        "logs_dir": observability["logs_dir"],
        "metrics_path": None if result.metrics_path is None else str(result.metrics_path),
        "metrics_jsonl": str(metrics_report),
        "preview": preview_metrics(metrics_report, limit=config.preview_metrics),
    }


def apply_rule_with_observability(rule: Any, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
    apply_with_report = getattr(rule, "apply_with_report", None)
    if callable(apply_with_report):
        applied = cast(Any, apply_with_report(**kwargs))
        return applied.dataset, filter_observability_from_report(applied.report)
    result = rule.apply(**kwargs)
    return result, filter_observability_from_result(result)


def filter_observability_from_report(report: Any) -> dict[str, Any]:
    return {
        "logs_dir": str(report.logs_dir),
        "elapsed_seconds": report.elapsed_seconds,
        "base_count": report.sample_count,
        "samples_per_second": report.samples_per_second,
    }


def filter_observability_from_result(result: Any) -> dict[str, Any]:
    logs_dir = getattr(result, "logs_dir", None)
    return {
        "logs_dir": None if logs_dir is None else str(logs_dir),
        "elapsed_seconds": getattr(result, "elapsed_seconds", None),
        "base_count": getattr(result, "base_count", None),
        "samples_per_second": getattr(result, "samples_per_second", None),
    }


@dataclass(frozen=True)
class TranslationQualityFactory:
    source_lang: Lang
    target_lang: Lang
    review_min_ratio: float
    review_max_ratio: float
    reject_min_ratio: float
    reject_max_ratio: float
    min_identical_script_chars: int

    def __call__(self) -> TranslationQuality:
        return TranslationQuality(
            TranslationQualityProfile(
                source_lang=self.source_lang,
                target_lang=self.target_lang,
                review_min_ratio=self.review_min_ratio,
                review_max_ratio=self.review_max_ratio,
                reject_min_ratio=self.reject_min_ratio,
                reject_max_ratio=self.reject_max_ratio,
                min_identical_script_chars=self.min_identical_script_chars,
            )
        )


def config_from_args(args: argparse.Namespace) -> TranslationFilterConfig:
    root_explicit = args.root is not None
    root = resolve_root(args.root)
    return TranslationFilterConfig(
        root=root,
        root_explicit=root_explicit,
        reports_dir=root / "reports",
        split=args.split,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        filter_rule_name=args.filter_rule_name,
        filter_device=args.filter_device,
        selected_labels=tuple(args.selected_labels),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        read_prefetch=args.read_prefetch,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
        filter_commit_samples=args.filter_commit_samples,
        max_shard_samples=args.max_shard_samples,
        preview_metrics=args.preview_metrics,
        quality_factory=TranslationQualityFactory(
            source_lang=Lang(args.source_lang),
            target_lang=Lang(args.target_lang),
            review_min_ratio=args.review_min_ratio,
            review_max_ratio=args.review_max_ratio,
            reject_min_ratio=args.reject_min_ratio,
            reject_max_ratio=args.reject_max_ratio,
            min_identical_script_chars=args.min_identical_script_chars,
        ),
    )


def configure_env(config: TranslationFilterConfig) -> None:
    return None


def run_config(config: TranslationFilterConfig) -> dict[str, Any]:
    return {
        "root": str(config.root),
        "tts_store": str(config.root / "base"),
        "split": config.split,
        "source_lang": config.source_lang,
        "target_lang": config.target_lang,
        "filter_rule_name": config.filter_rule_name,
        "filter_device": config.filter_device,
        "selected_labels": list(config.selected_labels),
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "read_prefetch": config.read_prefetch,
        "write_workers": config.write_workers,
        "write_prefetch": config.write_prefetch,
        "thresholds": {
            "review_min_ratio": config.quality_factory.review_min_ratio,
            "review_max_ratio": config.quality_factory.review_max_ratio,
            "reject_min_ratio": config.quality_factory.reject_min_ratio,
            "reject_max_ratio": config.quality_factory.reject_max_ratio,
            "min_identical_script_chars": config.quality_factory.min_identical_script_chars,
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter the prepared workspace WMT19 zh-en TTS dataset by translation quality."
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--source-lang", default="zh")
    parser.add_argument("--target-lang", default="en")
    parser.add_argument("--max-shard-samples", type=int, default=100_000)
    parser.add_argument("--filter-device", default="cpu")
    parser.add_argument(
        "--filter-rule-name",
        default="wmt19_zh_en_translation_quality_rules_v1",
    )
    parser.add_argument(
        "--selected-labels",
        nargs="+",
        default=["accept"],
    )
    parser.add_argument("--filter-commit-samples", type=int, default=100_000)
    parser.add_argument("--preview-metrics", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--read-prefetch", dest="read_prefetch", type=int)
    parser.add_argument("--write-workers", type=int, default=1)
    parser.add_argument("--write-prefetch", type=int)
    parser.add_argument("--review-min-ratio", type=float, default=0.2)
    parser.add_argument("--review-max-ratio", type=float, default=6.0)
    parser.add_argument("--reject-min-ratio", type=float, default=0.05)
    parser.add_argument("--reject-max-ratio", type=float, default=20.0)
    parser.add_argument("--min-identical-script-chars", type=int, default=4)
    return parser.parse_args(argv)
