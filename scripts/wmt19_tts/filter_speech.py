"""Apply speech-quality filtering to the prepared WMT19 TTS store.

The script consumes the MOSS-TTS waveform view, writes filter metrics and
summary reports, and leaves synthesis artifacts untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anydataset import FilterRule
from anydataset.filter import FilterApplyReport
from anydataset.quality.speech import SpeechQuality, SpeechQualityProfile
from anytrain.evaluator.speech import SpeechEvaluator, UTMOSEvaluator, WhisperASREvaluator

from scripts.wmt19_tts.io import preview_metrics, write_json, write_metrics_jsonl
from scripts.wmt19_tts.store import StoreFactory, resolve_root
from scripts.wmt19_tts.telemetry import gpu_monitor
from zhuyin.env import context, static_home

DEFAULT_RULE_NAME = (
    "wmt19_zh_en_tts_speech_quality_v2_utmos28_chrf50_len4_peak005_zhsimp"
)


@dataclass(frozen=True)
class SpeechFilterConfig:
    root: Path
    root_explicit: bool
    reports_dir: Path
    split: str
    filter_device: str
    filter_rule_name: str
    filter_commit_samples: int
    preview_metrics: int
    max_shard_samples: int
    num_workers: int
    read_prefetch: int | None
    write_workers: int
    write_prefetch: int | None
    gpu_sample_interval: float
    hf_endpoint: str | None
    quality_factory: SpeechQualityFactory


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        config = config_from_args(args)
        configure_env(config)
        config.reports_dir.mkdir(parents=True, exist_ok=True)

        started_at = time.perf_counter()
        filter_summary = apply_speech_filter(config)
        summary = {
            "config": run_config(config),
            "filter": filter_summary,
            "seconds": time.perf_counter() - started_at,
        }
        write_json(config.reports_dir / "speech_filter_summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def apply_speech_filter(config: SpeechFilterConfig) -> dict[str, Any]:
    dataset_factory = StoreFactory(
        config.root if config.root_explicit else None,
        config.split,
    )
    rule = quality_rule(config.filter_rule_name, config.quality_factory)
    with gpu_monitor(config.reports_dir, "speech", config.gpu_sample_interval) as gpu:
        start = time.perf_counter()
        applied = rule.apply_with_report(
            dataset_factory=dataset_factory,
            metrics=True,
            device=config.filter_device,
            num_workers=config.num_workers,
            prefetch_factor=config.read_prefetch,
            commit_samples=config.filter_commit_samples,
            max_shard_samples=config.max_shard_samples,
            write_workers=config.write_workers,
            write_prefetch=config.write_prefetch,
        )
        seconds = time.perf_counter() - start
    result = applied.dataset
    metrics_report = config.reports_dir / "speech_quality_metrics.jsonl"
    write_metrics_jsonl(metrics_report, result.iter_metrics())
    observability = filter_observability(applied.report)
    return {
        "seconds": seconds,
        "elapsed_seconds": observability["elapsed_seconds"],
        "base_count": observability["base_count"],
        "samples_per_second": observability["samples_per_second"],
        "gpu": gpu.summary(),
        "counts": dict(result.counts),
        "labels": list(result.labels),
        "accepted": result.counts.get("accept", 0),
        "rejected": result.counts.get("reject", 0),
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


@dataclass(frozen=True)
class SpeechQualityFactory:
    whisper_model: str
    quality_device: str | None
    whisper_root: Path
    min_utmos: float
    max_wer: float
    min_chrf: float
    max_duration_seconds: float | None
    max_seconds_per_text_unit: float
    min_peak_amplitude: float
    min_bleu: float

    def __call__(self) -> SpeechQuality:
        device = quality_device(self.quality_device)
        evaluator = SpeechEvaluator(
            asr=WhisperASREvaluator(
                model_name=self.whisper_model,
                device=device,
                download_root=self.whisper_root,
                decode_options={"temperature": 0.0},
            ),
            utmos=UTMOSEvaluator(
                device=device,
                backend_load_options={"trust_repo": True},
            ),
        )
        return SpeechQuality(
            profile=SpeechQualityProfile(
                min_utmos=self.min_utmos,
                max_wer=self.max_wer,
                min_chrf=self.min_chrf,
                max_duration_seconds=self.max_duration_seconds,
                max_seconds_per_text_unit=self.max_seconds_per_text_unit,
                min_peak_amplitude=self.min_peak_amplitude,
                min_bleu=self.min_bleu,
            ),
            evaluator=evaluator,
            decode_options={},
        )


def quality_device(override: str | None) -> str:
    if override is not None:
        return override
    device = os.environ.get("ANYDATASET_FILTER_DEVICE")
    if device is None:
        raise RuntimeError(
            "quality device is unset; pass --quality-device or run the filter through "
            "anydataset so ANYDATASET_FILTER_DEVICE is populated."
        )
    return device


def quality_rule(name: str, factory: SpeechQualityFactory) -> FilterRule:
    """Build a cache-safe speech rule while preserving the legacy default key."""

    return FilterRule(name, factory, **quality_rule_identity(factory))


def quality_rule_identity(factory: SpeechQualityFactory) -> dict[str, str]:
    """Return optional rule identity fields for a duration-aware policy."""

    content_id = quality_content_id(factory)
    return {} if content_id is None else {"content_id": content_id}


def quality_content_id(factory: SpeechQualityFactory) -> str | None:
    """Fingerprint duration-aware policies without invalidating legacy caches."""

    if factory.max_duration_seconds is None:
        return None
    payload = {
        "whisper_model": factory.whisper_model,
        "thresholds": {
            "min_utmos": factory.min_utmos,
            "max_wer": factory.max_wer,
            "min_chrf": factory.min_chrf,
            "max_duration_seconds": factory.max_duration_seconds,
            "max_seconds_per_text_unit": factory.max_seconds_per_text_unit,
            "min_peak_amplitude": factory.min_peak_amplitude,
            "min_bleu": factory.min_bleu,
        },
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_duration_rule_name(
    name: str,
    max_duration_seconds: float | None,
    *,
    option: str,
) -> None:
    """Require a declared rule revision for an absolute-duration policy."""

    if max_duration_seconds is not None and name == DEFAULT_RULE_NAME:
        raise ValueError(
            "--max-duration-seconds changes speech filter semantics; pass an explicit "
            f"new {option} instead of reusing {DEFAULT_RULE_NAME!r}."
        )


def config_from_args(args: argparse.Namespace) -> SpeechFilterConfig:
    validate_duration_rule_name(
        args.filter_rule_name,
        args.max_duration_seconds,
        option="--filter-rule-name",
    )
    root_explicit = args.root is not None
    root = resolve_root(args.root)
    return SpeechFilterConfig(
        root=root,
        root_explicit=root_explicit,
        reports_dir=root / "reports",
        split=args.split,
        filter_device=args.filter_device,
        filter_rule_name=args.filter_rule_name,
        filter_commit_samples=args.filter_commit_samples,
        preview_metrics=args.preview_metrics,
        max_shard_samples=args.max_shard_samples,
        num_workers=args.num_workers,
        read_prefetch=args.read_prefetch,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
        gpu_sample_interval=args.gpu_sample_interval,
        hf_endpoint=args.hf_endpoint,
        quality_factory=SpeechQualityFactory(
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
    )


def configure_env(config: SpeechFilterConfig) -> None:
    if config.hf_endpoint is not None:
        os.environ["HF_ENDPOINT"] = config.hf_endpoint


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    if value is None:
        return default
    if not value:
        raise ValueError(f"{name} must not be empty.")
    return Path(value).expanduser()


def run_config(config: SpeechFilterConfig) -> dict[str, Any]:
    return {
        "root": str(config.root),
        "tts_store": str(config.root / "base"),
        "split": config.split,
        "filter_device": config.filter_device,
        "quality_device": config.quality_factory.quality_device,
        "whisper_model": config.quality_factory.whisper_model,
        "filter_rule_name": config.filter_rule_name,
        "num_workers": config.num_workers,
        "read_prefetch": config.read_prefetch,
        "write_workers": config.write_workers,
        "write_prefetch": config.write_prefetch,
        "gpu_sample_interval": config.gpu_sample_interval,
        "thresholds": {
            "min_utmos": config.quality_factory.min_utmos,
            "max_wer": config.quality_factory.max_wer,
            "min_chrf": config.quality_factory.min_chrf,
            "max_duration_seconds": config.quality_factory.max_duration_seconds,
            "max_seconds_per_text_unit": config.quality_factory.max_seconds_per_text_unit,
            "min_peak_amplitude": config.quality_factory.min_peak_amplitude,
            "min_bleu": config.quality_factory.min_bleu,
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter the prepared workspace WMT19 zh-en TTS dataset by speech quality."
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-shard-samples", type=int, default=100_000)
    parser.add_argument("--filter-device", default="auto")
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
            "--filter-rule-name"
        ),
    )
    parser.add_argument("--max-seconds-per-text-unit", type=float, default=4.0)
    parser.add_argument("--min-peak-amplitude", type=float, default=0.05)
    parser.add_argument("--min-bleu", type=float, default=None)
    parser.add_argument(
        "--filter-rule-name",
        default=DEFAULT_RULE_NAME,
    )
    parser.add_argument("--filter-commit-samples", type=int, default=16)
    parser.add_argument("--preview-metrics", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--read-prefetch", dest="read_prefetch", type=int)
    parser.add_argument("--write-workers", type=int, default=1)
    parser.add_argument("--write-prefetch", type=int)
    parser.add_argument(
        "--gpu-sample-interval",
        type=float,
        default=5.0,
        help="seconds between nvidia-smi GPU utilization samples; <=0 disables sampling",
    )
    parser.add_argument("--hf-endpoint")
    return parser.parse_args(argv)
