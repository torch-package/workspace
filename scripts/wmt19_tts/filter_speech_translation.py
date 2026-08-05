"""Apply chained translation and speech quality filters to WMT19 TTS.

The script composes the reusable text-translation and speech-quality predicates
as cached anydataset filter stages. Reports live under the WMT19 TTS reports
root resolved by workspace environment settings.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import auto
from pathlib import Path
from typing import Any

from anydataset import FilterRule
from anydataset.filter import FilterApplyReport, FilterApplyResult, FilteredDataset
from anydataset.filter.cache.storage import read_partitions

from scripts.wmt19_tts import filter_speech as speech_filter
from scripts.wmt19_tts import filter_translation as translation_filter
from scripts.wmt19_tts import selection
from scripts.wmt19_tts.io import preview_metrics, write_json, write_metrics_jsonl
from scripts.wmt19_tts.store import StoreFactory, resolve_root
from scripts.wmt19_tts.telemetry import gpu_monitor
from zhuyin._compat import StrEnum
from zhuyin.env import context, static_home


class Stage(StrEnum):
    TRANSLATION = auto()
    SPEECH = auto()


@dataclass(frozen=True)
class SpeechTranslationConfig:
    root: Path
    root_explicit: bool
    reports_dir: Path
    split: str
    order: tuple[Stage, ...]
    max_shard_samples: int
    preview_metrics: int
    gpu_sample_interval: float
    hf_endpoint: str | None
    translation_rule_name: str
    translation_labels: tuple[str, ...]
    translation_device: str
    translation_commit_samples: int
    translation_batch_size: int
    translation_num_workers: int
    translation_read_prefetch: int | None
    translation_write_workers: int
    translation_write_prefetch: int | None
    translation_quality_factory: translation_filter.TranslationQualityFactory
    speech_rule_name: str
    speech_filter_device: str
    speech_commit_samples: int
    speech_num_workers: int
    speech_read_prefetch: int | None
    speech_write_workers: int
    speech_write_prefetch: int | None
    speech_quality_factory: speech_filter.SpeechQualityFactory
    publish_revision: str | None
    publish_store_dir: str
    publish_cache_path: Path | None
    publish_labels: tuple[str, ...]


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        config = config_from_args(args)
        configure_env(config)
        config.reports_dir.mkdir(parents=True, exist_ok=True)

        started_at = time.perf_counter()
        if config.publish_revision is not None:
            summary = {
                "config": run_config(config),
                "selection": publish_cached_selection(config),
                "seconds": time.perf_counter() - started_at,
            }
        else:
            stages, _final = apply_filters_with_final(config)
            summary = {
                "config": run_config(config),
                "stages": stages,
                "final": stages[-1],
                "seconds": time.perf_counter() - started_at,
            }
        write_json(config.reports_dir / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def apply_filters(config: SpeechTranslationConfig) -> list[dict[str, Any]]:
    summaries, _final = apply_filters_with_final(config)
    return summaries


def apply_filters_with_final(
    config: SpeechTranslationConfig,
) -> tuple[list[dict[str, Any]], FilteredDataset]:
    factory: Any = StoreFactory(
        config.root if config.root_explicit else None,
        config.split,
    )
    summaries: list[dict[str, Any]] = []
    final: FilteredDataset | None = None
    for stage in config.order:
        if stage is Stage.TRANSLATION:
            with gpu_monitor(
                config.reports_dir,
                Stage.TRANSLATION.value,
                config.gpu_sample_interval,
            ) as gpu:
                started_at = time.perf_counter()
                applied = apply_translation_stage(config, factory)
                seconds = time.perf_counter() - started_at
            result = applied.dataset
            summaries.append(
                translation_summary(
                    config,
                    result,
                    applied.report,
                    seconds=seconds,
                    gpu=gpu.summary(),
                )
            )
            selected = result.select_by(*config.translation_labels)
            final = selected
            factory = selected.dataset_factory
        if stage is Stage.SPEECH:
            with gpu_monitor(
                config.reports_dir,
                Stage.SPEECH.value,
                config.gpu_sample_interval,
            ) as gpu:
                started_at = time.perf_counter()
                applied = apply_speech_stage(config, factory)
                seconds = time.perf_counter() - started_at
            result = applied.dataset
            summaries.append(
                speech_summary(
                    config,
                    result,
                    applied.report,
                    seconds=seconds,
                    gpu=gpu.summary(),
                )
            )
            selected = result.select_by("accept")
            final = selected
            factory = selected.dataset_factory
    if final is None:
        raise RuntimeError("speech-translation filter did not run any stages.")
    return summaries, final


def publish_cached_selection(config: SpeechTranslationConfig) -> dict[str, Any]:
    """Publish selected indices from an already-audited ready filter cache."""

    if config.publish_revision is None:
        raise ValueError("publish revision is unset.")
    if config.publish_cache_path is None:
        raise ValueError("publishing a selection requires --publish-cache-path.")
    indices = cache_indices(config.publish_cache_path, config.publish_labels)
    output = selection.publish(
        config.root,
        store_dir=config.publish_store_dir,
        revision=config.publish_revision,
        split=config.split,
        indices=indices,
        policy=selection_policy(
            config,
            {
                "stage": "cache",
                "selected_labels": list(config.publish_labels),
                "selected_count": len(indices),
            },
        ),
    )
    return {
        "revision": config.publish_revision,
        "store_dir": config.publish_store_dir,
        "split": config.split,
        "labels": list(config.publish_labels),
        "count": len(indices),
        "cache_path": str(config.publish_cache_path),
        "path": str(output),
    }


def cache_indices(cache_path: Path, labels: Sequence[str]) -> tuple[int, ...]:
    """Read selected global sample indices from one ready anydataset filter cache."""

    if not labels:
        raise ValueError("publish labels must not be empty.")
    cache_path = Path(cache_path)
    if (cache_path / "current.json").is_file():
        raise ValueError(
            "publish cache path must be a concrete final filter generation from "
            "summary.json final.cache_path, not a mutable cache root."
        )
    if not (cache_path / ".ready").is_file():
        raise ValueError(f"filter cache generation is not ready: {cache_path}")
    partitions = read_partitions(cache_path)
    missing = tuple(label for label in labels if label not in partitions)
    if missing:
        raise ValueError(f"filter cache is missing selected labels: {missing!r}.")
    selected = {int(index) for label in labels for index in partitions[label]}
    return tuple(sorted(selected))


def publish_selection(
    config: SpeechTranslationConfig,
    stages: Sequence[Mapping[str, Any]],
    dataset: FilteredDataset,
) -> dict[str, Any]:
    """Publish the final chained filter result as an immutable store selection."""

    if config.publish_revision is None:
        raise ValueError("publish revision is unset.")
    indices = tuple(dataset.iter_indices())
    selected_count = int(stages[-1]["selected_count"])
    if len(indices) != selected_count:
        raise ValueError("published selection index count does not match final summary.")
    output = selection.publish(
        config.root,
        store_dir=config.publish_store_dir,
        revision=config.publish_revision,
        split=config.split,
        indices=indices,
        policy=selection_policy(
            config,
            {
                "stage": str(stages[-1]["name"]),
                "selected_labels": list(stages[-1]["selected_labels"]),
                "selected_count": int(stages[-1]["selected_count"]),
            },
        ),
    )
    return {
        "revision": config.publish_revision,
        "store_dir": config.publish_store_dir,
        "split": config.split,
        "count": selected_count,
        "path": str(output),
    }


def apply_translation_stage(
    config: SpeechTranslationConfig,
    dataset_factory: Any,
) -> FilterApplyResult:
    rule = FilterRule(
        config.translation_rule_name,
        config.translation_quality_factory,
    )
    return rule.apply_with_report(
        dataset_factory=dataset_factory,
        metrics=True,
        device=config.translation_device,
        batch_size=config.translation_batch_size,
        num_workers=config.translation_num_workers,
        prefetch_factor=config.translation_read_prefetch,
        commit_samples=config.translation_commit_samples,
        max_shard_samples=config.max_shard_samples,
        write_workers=config.translation_write_workers,
        write_prefetch=config.translation_write_prefetch,
    )


def apply_speech_stage(
    config: SpeechTranslationConfig,
    dataset_factory: Any,
) -> FilterApplyResult:
    rule = FilterRule(
        config.speech_rule_name,
        config.speech_quality_factory,
        **speech_filter.quality_rule_identity(config.speech_quality_factory),
    )
    return rule.apply_with_report(
        dataset_factory=dataset_factory,
        metrics=True,
        device=config.speech_filter_device,
        num_workers=config.speech_num_workers,
        prefetch_factor=config.speech_read_prefetch,
        commit_samples=config.speech_commit_samples,
        max_shard_samples=config.max_shard_samples,
        write_workers=config.speech_write_workers,
        write_prefetch=config.speech_write_prefetch,
    )


def translation_summary(
    config: SpeechTranslationConfig,
    result: FilteredDataset,
    report: FilterApplyReport,
    *,
    seconds: float,
    gpu: Mapping[str, object],
) -> dict[str, Any]:
    metrics_report = config.reports_dir / "translation_quality_metrics.jsonl"
    write_metrics_jsonl(metrics_report, result.iter_metrics())
    observability = filter_observability(report)
    return {
        "name": Stage.TRANSLATION.value,
        "rule_name": config.translation_rule_name,
        "seconds": seconds,
        "elapsed_seconds": observability["elapsed_seconds"],
        "base_count": observability["base_count"],
        "samples_per_second": observability["samples_per_second"],
        "gpu": dict(gpu),
        "counts": dict(result.counts),
        "labels": list(result.labels),
        "selected_labels": list(config.translation_labels),
        "selected_count": sum(
            result.counts.get(label, 0) for label in config.translation_labels
        ),
        "cache_path": str(result.cache_path),
        "logs_dir": observability["logs_dir"],
        "metrics_path": None if result.metrics_path is None else str(result.metrics_path),
        "metrics_jsonl": str(metrics_report),
        "preview": preview_metrics(metrics_report, limit=config.preview_metrics),
    }


def speech_summary(
    config: SpeechTranslationConfig,
    result: FilteredDataset,
    report: FilterApplyReport,
    *,
    seconds: float,
    gpu: Mapping[str, object],
) -> dict[str, Any]:
    metrics_report = config.reports_dir / "speech_quality_metrics.jsonl"
    write_metrics_jsonl(metrics_report, result.iter_metrics())
    observability = filter_observability(report)
    return {
        "name": Stage.SPEECH.value,
        "rule_name": config.speech_rule_name,
        "seconds": seconds,
        "elapsed_seconds": observability["elapsed_seconds"],
        "base_count": observability["base_count"],
        "samples_per_second": observability["samples_per_second"],
        "gpu": dict(gpu),
        "counts": dict(result.counts),
        "labels": list(result.labels),
        "selected_labels": ["accept"],
        "selected_count": result.counts.get("accept", 0),
        "cache_path": str(result.cache_path),
        "logs_dir": observability["logs_dir"],
        "metrics_path": None if result.metrics_path is None else str(result.metrics_path),
        "metrics_jsonl": str(metrics_report),
        "preview": preview_metrics(metrics_report, limit=config.preview_metrics),
    }


def filter_observability(report: FilterApplyReport) -> dict[str, Any]:
    return {
        "logs_dir": str(report.logs_dir),
        "elapsed_seconds": report.elapsed_seconds,
        "base_count": report.sample_count,
        "samples_per_second": report.samples_per_second,
    }


def config_from_args(args: argparse.Namespace) -> SpeechTranslationConfig:
    speech_filter.validate_duration_rule_name(
        args.speech_rule_name,
        args.max_duration_seconds,
        option="--speech-rule-name",
    )
    root_explicit = args.root is not None
    root = resolve_root(args.root)
    return SpeechTranslationConfig(
        root=root,
        root_explicit=root_explicit,
        reports_dir=root / "reports" / "speech_translation",
        split=args.split,
        order=args.order,
        max_shard_samples=args.max_shard_samples,
        preview_metrics=args.preview_metrics,
        gpu_sample_interval=args.gpu_sample_interval,
        hf_endpoint=args.hf_endpoint,
        translation_rule_name=args.translation_rule_name,
        translation_labels=tuple(args.translation_labels),
        translation_device=args.translation_device,
        translation_commit_samples=args.translation_commit_samples,
        translation_batch_size=args.translation_batch_size,
        translation_num_workers=args.translation_num_workers,
        translation_read_prefetch=args.translation_read_prefetch,
        translation_write_workers=args.translation_write_workers,
        translation_write_prefetch=args.translation_write_prefetch,
        translation_quality_factory=translation_filter.TranslationQualityFactory(
            source_lang=translation_filter.Lang(args.source_lang),
            target_lang=translation_filter.Lang(args.target_lang),
            review_min_ratio=args.review_min_ratio,
            review_max_ratio=args.review_max_ratio,
            reject_min_ratio=args.reject_min_ratio,
            reject_max_ratio=args.reject_max_ratio,
            min_identical_script_chars=args.min_identical_script_chars,
        ),
        speech_rule_name=args.speech_rule_name,
        speech_filter_device=args.speech_filter_device,
        speech_commit_samples=args.speech_commit_samples,
        speech_num_workers=args.speech_num_workers,
        speech_read_prefetch=args.speech_read_prefetch,
        speech_write_workers=args.speech_write_workers,
        speech_write_prefetch=args.speech_write_prefetch,
        speech_quality_factory=speech_filter.SpeechQualityFactory(
            whisper_model=args.whisper_model,
            quality_device=args.quality_device,
            whisper_root=_env_path(
                "ANYTRAIN_WHISPER_ROOT",
                static_home() / "whisper",
            ),
            min_utmos=args.min_utmos,
            max_wer=args.max_wer,
            min_chrf=args.min_chrf,
            max_duration_seconds=args.max_duration_seconds,
            max_seconds_per_text_unit=args.max_seconds_per_text_unit,
            min_peak_amplitude=args.min_peak_amplitude,
            min_bleu=args.min_bleu,
        ),
        publish_revision=args.publish_revision,
        publish_store_dir=args.publish_store_dir,
        publish_cache_path=args.publish_cache_path,
        publish_labels=tuple(args.publish_labels),
    )


def configure_env(config: SpeechTranslationConfig) -> None:
    if config.hf_endpoint is not None:
        os.environ["HF_ENDPOINT"] = config.hf_endpoint


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    if value is None:
        return default
    if not value:
        raise ValueError(f"{name} must not be empty.")
    return Path(value).expanduser()


def run_config(config: SpeechTranslationConfig) -> dict[str, Any]:
    return {
        "root": str(config.root),
        "tts_store": str(config.root / "base"),
        "split": config.split,
        "order": [stage.value for stage in config.order],
        "gpu_sample_interval": config.gpu_sample_interval,
        "translation": {
            "rule_name": config.translation_rule_name,
            "device": config.translation_device,
            "selected_labels": list(config.translation_labels),
            "batch_size": config.translation_batch_size,
            "num_workers": config.translation_num_workers,
            "read_prefetch": config.translation_read_prefetch,
            "write_workers": config.translation_write_workers,
            "write_prefetch": config.translation_write_prefetch,
            "source_lang": config.translation_quality_factory.source_lang.value,
            "target_lang": config.translation_quality_factory.target_lang.value,
            "thresholds": {
                "review_min_ratio": config.translation_quality_factory.review_min_ratio,
                "review_max_ratio": config.translation_quality_factory.review_max_ratio,
                "reject_min_ratio": config.translation_quality_factory.reject_min_ratio,
                "reject_max_ratio": config.translation_quality_factory.reject_max_ratio,
                "min_identical_script_chars": config.translation_quality_factory.min_identical_script_chars,
            },
        },
        "speech": {
            "rule_name": config.speech_rule_name,
            "filter_device": config.speech_filter_device,
            "quality_device": config.speech_quality_factory.quality_device,
            "whisper_model": config.speech_quality_factory.whisper_model,
            "num_workers": config.speech_num_workers,
            "read_prefetch": config.speech_read_prefetch,
            "write_workers": config.speech_write_workers,
            "write_prefetch": config.speech_write_prefetch,
            "thresholds": {
                "min_utmos": config.speech_quality_factory.min_utmos,
                "max_wer": config.speech_quality_factory.max_wer,
                "min_chrf": config.speech_quality_factory.min_chrf,
                "max_duration_seconds": config.speech_quality_factory.max_duration_seconds,
                "max_seconds_per_text_unit": config.speech_quality_factory.max_seconds_per_text_unit,
                "min_peak_amplitude": config.speech_quality_factory.min_peak_amplitude,
                "min_bleu": config.speech_quality_factory.min_bleu,
            },
        },
        "publish": {
            "revision": config.publish_revision,
            "store_dir": config.publish_store_dir,
            "cache_path": None
            if config.publish_cache_path is None
            else str(config.publish_cache_path),
            "labels": list(config.publish_labels),
        },
    }


def selection_policy(
    config: SpeechTranslationConfig,
    final: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the path-neutral policy stored with a published selection."""

    return {
        "task": "speech_translation",
        "order": [stage.value for stage in config.order],
        "translation": {
            "rule_name": config.translation_rule_name,
            "selected_labels": list(config.translation_labels),
            "source_lang": config.translation_quality_factory.source_lang.value,
            "target_lang": config.translation_quality_factory.target_lang.value,
            "thresholds": {
                "review_min_ratio": config.translation_quality_factory.review_min_ratio,
                "review_max_ratio": config.translation_quality_factory.review_max_ratio,
                "reject_min_ratio": config.translation_quality_factory.reject_min_ratio,
                "reject_max_ratio": config.translation_quality_factory.reject_max_ratio,
                "min_identical_script_chars": config.translation_quality_factory.min_identical_script_chars,
            },
        },
        "speech": {
            "rule_name": config.speech_rule_name,
            "selected_labels": ["accept"],
            "whisper_model": config.speech_quality_factory.whisper_model,
            "thresholds": {
                "min_utmos": config.speech_quality_factory.min_utmos,
                "max_wer": config.speech_quality_factory.max_wer,
                "min_chrf": config.speech_quality_factory.min_chrf,
                "max_duration_seconds": config.speech_quality_factory.max_duration_seconds,
                "max_seconds_per_text_unit": config.speech_quality_factory.max_seconds_per_text_unit,
                "min_peak_amplitude": config.speech_quality_factory.min_peak_amplitude,
                "min_bleu": config.speech_quality_factory.min_bleu,
            },
        },
        "final": {
            "stage": str(final["stage"]),
            "selected_labels": list(final["selected_labels"]),
            "selected_count": int(final["selected_count"]),
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter WMT19 zh-en TTS by chained translation and speech quality."
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--order", type=parse_order, default=parse_order("translation,speech"))
    parser.add_argument("--max-shard-samples", type=int, default=100_000)
    parser.add_argument("--preview-metrics", type=int, default=5)
    parser.add_argument(
        "--gpu-sample-interval",
        type=float,
        default=5.0,
        help="seconds between nvidia-smi GPU utilization samples; <=0 disables sampling",
    )
    parser.add_argument("--hf-endpoint")

    parser.add_argument("--source-lang", default="zh")
    parser.add_argument("--target-lang", default="en")
    parser.add_argument("--translation-device", default="cpu")
    parser.add_argument(
        "--translation-rule-name",
        default="wmt19_zh_en_translation_quality_rules_v1",
    )
    parser.add_argument("--translation-labels", nargs="+", default=["accept"])
    parser.add_argument("--translation-commit-samples", type=int, default=100_000)
    parser.add_argument("--translation-batch-size", type=int, default=1)
    parser.add_argument("--translation-num-workers", type=int, default=0)
    parser.add_argument(
        "--translation-read-prefetch",
        dest="translation_read_prefetch",
        type=int,
    )
    parser.add_argument("--translation-write-workers", type=int, default=1)
    parser.add_argument("--translation-write-prefetch", type=int)
    parser.add_argument("--review-min-ratio", type=float, default=0.2)
    parser.add_argument("--review-max-ratio", type=float, default=6.0)
    parser.add_argument("--reject-min-ratio", type=float, default=0.05)
    parser.add_argument("--reject-max-ratio", type=float, default=20.0)
    parser.add_argument("--min-identical-script-chars", type=int, default=4)

    parser.add_argument("--speech-filter-device", default="auto")
    parser.add_argument("--quality-device")
    parser.add_argument("--whisper-model", default="large-v3-turbo")
    parser.add_argument("--min-utmos", type=float, default=2.8)
    parser.add_argument("--max-wer", type=float, default=None)
    parser.add_argument("--min-chrf", type=float, default=50.0)
    parser.add_argument(
        "--max-duration-seconds",
        type=float,
        default=None,
        help=(
            "optional absolute waveform-duration cap; requires an explicit new "
            "--speech-rule-name"
        ),
    )
    parser.add_argument("--max-seconds-per-text-unit", type=float, default=4.0)
    parser.add_argument("--min-peak-amplitude", type=float, default=0.05)
    parser.add_argument("--min-bleu", type=float, default=None)
    parser.add_argument(
        "--speech-rule-name",
        default=speech_filter.DEFAULT_RULE_NAME,
    )
    parser.add_argument("--speech-commit-samples", type=int, default=16)
    parser.add_argument("--speech-num-workers", type=int, default=1)
    parser.add_argument("--speech-read-prefetch", dest="speech_read_prefetch", type=int)
    parser.add_argument("--speech-write-workers", type=int, default=1)
    parser.add_argument("--speech-write-prefetch", type=int)
    parser.add_argument(
        "--publish-revision",
        help=(
            "publish the final selected indices under root/selections; "
            "for example speech_translation_v1"
        ),
    )
    parser.add_argument("--publish-store-dir", default="base")
    parser.add_argument(
        "--publish-cache-path",
        type=Path,
        help="ready final filter cache generation to publish without rerunning filters",
    )
    parser.add_argument("--publish-labels", nargs="+", default=["accept"])
    return parser.parse_args(argv)


def parse_order(value: str) -> tuple[Stage, ...]:
    stages = tuple(Stage(item.strip()) for item in value.split(",") if item.strip())
    if stages not in (
        (Stage.TRANSLATION, Stage.SPEECH),
        (Stage.SPEECH, Stage.TRANSLATION),
    ):
        raise argparse.ArgumentTypeError(
            "order must be `translation,speech` or `speech,translation`."
        )
    return stages
