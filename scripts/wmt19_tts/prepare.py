"""Build the prepared WMT19 TTS store used by workspace dataset loaders.

The script turns each WMT19 text sample into one paired source/target audio
sample. Source audio is generated first and immediately used as the target TTS
reference for the same sample, so partial materialization can publish a dense
prefix without relying on separate source/target intermediate stores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, cast

import torch
from anydataset import AnyDataset, Preset
from anydataset.provider.moss_tts import MossTTSProvider
from anydataset.store import DatasetWriter, MaterializationStatus, SampleMaterializer
from anydataset.store.reader import read_store_manifest
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    FileBytes,
    Modality,
    Role,
    Sample,
    Source,
    Spec,
    TextItem,
    TextView,
)
from anytrain.tts import TTSOptions

from scripts.wmt19_tts.io import (
    Stage,
    is_ready_store,
    ready_stage,
    store_sample_count,
    write_json,
)
from scripts.wmt19_tts.io import (
    stage as new_stage,
)
from scripts.wmt19_tts.storage import (
    StorageProjectionMonitor,
    audio_storage_metric,
    encode_audio_file,
    storage_monitor,
)
from scripts.wmt19_tts.store import resolve_root
from scripts.wmt19_tts.telemetry import GpuTelemetry, gpu_monitor, summarize_gpu_csv
from zhuyin.datasets.wmt19 import _wmt19_tts_store as moss_tts_dataset
from zhuyin.datasets.wmt19._wmt19_tts_store import WMT19_TTS
from zhuyin.env import context, static_home

TTS_STORE_DIR = "base"
DEFAULT_TTS_REFERENCE_SECONDS = 8.0
DEFAULT_TTS_COMMIT_SAMPLES = 32
DEFAULT_AUDIO_FORMAT = "flac"
DEFAULT_PCM_BITS = 16
DEFAULT_MAX_SHARD_BYTES = 1 << 30
DEFAULT_STORAGE_LOG_INTERVAL = 30.0
DEFAULT_STORAGE_EMA_ALPHA = 0.05
DEFAULT_STORAGE_OPUS_PROBE_EVERY = 64
DEFAULT_STORAGE_OPUS_COMPRESSION_LEVEL = 0.8
_STORAGE_OPUS_WARMUP_PAIRS = 4
INPUT_PROVENANCE_KEY = "input_id"
PROVIDER_PROVENANCE_KEY = "provider_id"
TTS_METRICS_DIR_ENV = "WMT19_TTS_METRICS_DIR"


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        config = config_from_args(args)
        configure_env(config)
        config.reports_dir.mkdir(parents=True, exist_ok=True)

        started_at = time.perf_counter()
        stage = write_tts_store(config)
        summary = {
            "config": run_config(config),
            "stage": stage,
            "seconds": time.perf_counter() - started_at,
        }
        write_json(config.reports_dir / "prepare_tts_summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


@dataclass(frozen=True)
class MossTTSConfig:
    model: str
    codec_model: str
    hf_home: Path
    local_files_only: bool
    trust_remote_code: bool
    dtype: str
    attn_implementation: str
    sample_rate: int | None
    max_new_tokens: int | None
    temperature: float | None
    top_p: float | None
    seed: int | None
    do_sample: bool | None


@dataclass(frozen=True)
class TTSPrepareConfig:
    root: Path
    tts_store: Path
    reports_dir: Path
    split: str
    source_lang: str
    target_lang: str
    offset: int
    limit: int
    cleanup_work: bool
    dataset_id: str
    devices: str
    max_shard_samples: int
    max_shard_bytes: int | None
    audio_format: str
    pcm_bits: int
    tts_batch_size: int
    tts_commit_samples: int
    tts_write_workers: int
    max_new_samples: int | None
    snapshot_store: Path | None
    snapshot_only: bool
    tts_reference_seconds: float | None
    gpu_sample_interval: float
    storage_log_interval: float
    storage_ema_alpha: float
    storage_opus_probe_every: int
    storage_opus_compression_level: float
    hf_endpoint: str | None
    moss: MossTTSConfig


def write_tts_store(config: TTSPrepareConfig) -> Stage:
    if config.cleanup_work and (
        config.max_new_samples is not None or config.snapshot_only
    ):
        raise ValueError("--cleanup-work requires a finalized TTS store.")
    if config.snapshot_only and config.max_new_samples is not None:
        raise ValueError("--snapshot-only does not generate new samples.")
    if config.snapshot_only and config.snapshot_store is None:
        raise ValueError("--snapshot-only requires --snapshot-store.")
    if (
        config.snapshot_store is not None
        and config.max_new_samples is None
        and not config.snapshot_only
    ):
        raise ValueError("--snapshot-store requires --max-new-samples.")
    if is_ready_store(config.tts_store) and not config.snapshot_only:
        validate_tts_store(config.tts_store, config)
        return ready_stage("tts", config.tts_store)

    start = time.perf_counter()
    work = config.root / "work" / "base"
    text_store = work / "text"
    input_id = tts_input_id(config)
    dataset_factory = TextStoreFactory(text_store, config.split)
    provider_factory = MossTTSSampleFactory(
        config.moss,
        config.tts_reference_seconds,
        config.audio_format,
        config.pcm_bits,
        config.storage_opus_probe_every,
        config.storage_opus_compression_level,
    )
    materializer = SampleMaterializer(
        config.tts_store,
        split=config.split,
        max_shard_samples=config.max_shard_samples,
        max_shard_bytes=config.max_shard_bytes,
        batch_size=config.tts_batch_size,
        commit_samples=config.tts_commit_samples,
        write_workers=config.tts_write_workers,
        input_id=input_id,
        provider_id=moss_tts_provider_id(
            config.moss,
            config.tts_reference_seconds,
            audio_format=config.audio_format,
            pcm_bits=config.pcm_bits,
        ),
    )

    if config.snapshot_only:
        if not is_ready_store(text_store):
            raise ValueError(
                "--snapshot-only requires an existing ready text store: "
                f"{text_store}."
            )
        validate_text_store(text_store, config)
        metrics_dir = tts_metrics_dir(config)
        snapshot_gpu: GpuTelemetry | None = None
        snapshot_publish_seconds: float | None = None
        try:
            with gpu_monitor(config.reports_dir, "tts", 0.0) as snapshot_gpu:
                snapshot_started_at = time.perf_counter()
                try:
                    snapshot = materializer.snapshot(
                        cast(Path, config.snapshot_store),
                        dataset_factory=dataset_factory,
                        provider_factory=provider_factory,
                    )
                finally:
                    snapshot_publish_seconds = (
                        time.perf_counter() - snapshot_started_at
                    )
            elapsed = time.perf_counter() - start
            stage = new_stage(
                "tts-snapshot",
                snapshot,
                seconds=elapsed,
                sample_count=store_sample_count(snapshot),
            )
            gpu_summary, sample_metrics = tts_efficiency_summary(
                snapshot_gpu,
                metrics_dir,
            )
            sample_metrics = with_lifecycle_metrics(
                sample_metrics,
                end_to_end_seconds=elapsed,
                snapshot_seconds=snapshot_publish_seconds,
            )
            return with_efficiency(stage, gpu_summary, sample_metrics)
        except Exception as error:
            if snapshot_gpu is not None:
                write_tts_failure_report_best_effort(
                    config,
                    snapshot_gpu,
                    metrics_dir,
                    error,
                    end_to_end_seconds=time.perf_counter() - start,
                    snapshot_seconds=snapshot_publish_seconds,
                )
            raise

    if not is_ready_store(text_store):
        DatasetWriter(
            text_store,
            dataset_id=config.dataset_id,
            split=config.split,
            max_shard_samples=config.max_shard_samples,
            provenance={INPUT_PROVENANCE_KEY: input_id},
        ).write(
            limited_wmt19_samples(
                split=config.split,
                source_lang=config.source_lang,
                target_lang=config.target_lang,
                offset=config.offset,
                limit=config.limit,
            )
        )
    else:
        validate_text_store(text_store, config)

    expected_pairs = store_sample_count(text_store)
    metrics_dir = tts_metrics_dir(config)
    previous_metrics_dir = os.environ.get(TTS_METRICS_DIR_ENV)
    os.environ[TTS_METRICS_DIR_ENV] = str(metrics_dir)
    gpu: GpuTelemetry | None = None
    storage: StorageProjectionMonitor | None = None
    snapshot_seconds: float | None = None
    try:
        try:
            with gpu_monitor(
                config.reports_dir,
                "tts",
                config.gpu_sample_interval,
            ) as gpu, storage_monitor(
                metrics_dir,
                expected_pairs=expected_pairs,
                output_dir=metrics_dir,
                interval=config.storage_log_interval,
                ema_alpha=config.storage_ema_alpha,
                pcm_bits=config.pcm_bits,
                opus_compression_level=config.storage_opus_compression_level,
                free_space_path=config.root,
            ) as storage:
                try:
                    result = materializer.write(
                        dataset_factory=dataset_factory,
                        provider_factory=provider_factory,
                        devices=config.devices,
                        max_new_samples=config.max_new_samples,
                        finalize=config.max_new_samples is None,
                    )
                except Exception as error:
                    write_tts_event_best_effort(
                        "materialization_failed",
                        {"error_type": type(error).__name__},
                    )
                    raise
                write_tts_event("materialization_completed", {})
        finally:
            if previous_metrics_dir is None:
                os.environ.pop(TTS_METRICS_DIR_ENV, None)
            else:
                os.environ[TTS_METRICS_DIR_ENV] = previous_metrics_dir

        stage_name: str
        stage_path: Path
        stage_sample_count: int
        if isinstance(result, MaterializationStatus):
            if config.snapshot_store is not None:
                snapshot_started_at = time.perf_counter()
                try:
                    snapshot = materializer.snapshot(
                        config.snapshot_store,
                        dataset_factory=dataset_factory,
                        provider_factory=provider_factory,
                    )
                finally:
                    snapshot_seconds = time.perf_counter() - snapshot_started_at
                stage_name = "tts-snapshot"
                stage_path = snapshot
                stage_sample_count = store_sample_count(snapshot)
            else:
                stage_name = "tts-progress"
                stage_path = result.output_dir
                stage_sample_count = result.completed
        else:
            stage_name = "tts"
            stage_path = result
            stage_sample_count = store_sample_count(result)
        if config.cleanup_work:
            shutil.rmtree(work)
        elapsed = time.perf_counter() - start
        stage = new_stage(
            stage_name,
            stage_path,
            seconds=elapsed,
            sample_count=stage_sample_count,
        )
        if gpu is None:
            raise RuntimeError("WMT19 TTS GPU telemetry did not initialize.")
        gpu_summary, sample_metrics = tts_efficiency_summary(gpu, metrics_dir)
        sample_metrics = with_lifecycle_metrics(
            sample_metrics,
            end_to_end_seconds=elapsed,
            snapshot_seconds=snapshot_seconds,
        )
        if storage is None:
            raise RuntimeError("WMT19 TTS storage telemetry did not initialize.")
        stage = with_efficiency(
            stage,
            gpu_summary,
            sample_metrics,
            storage.summary(),
        )
        return stage
    except Exception as error:
        if gpu is not None:
            write_tts_failure_report_best_effort(
                config,
                gpu,
                metrics_dir,
                error,
                storage=storage,
                end_to_end_seconds=time.perf_counter() - start,
                snapshot_seconds=snapshot_seconds,
            )
        raise


@dataclass(frozen=True)
class TextStoreFactory:
    path: Path
    split: str

    def __call__(self) -> AnyDataset:
        return store_dataset(self.path, self.split)


@dataclass(frozen=True)
class MossTTSSampleFactory:
    config: MossTTSConfig
    reference_seconds: float | None
    audio_format: str
    pcm_bits: int
    storage_opus_probe_every: int
    storage_opus_compression_level: float

    def __call__(self, device: str) -> MossTTSSampleProvider:
        return MossTTSSampleProvider(
            provider=MossTTSFactory(self.config, reference_role=None)(device),
            reference_seconds=self.reference_seconds,
            device=device,
            audio_format=self.audio_format,
            pcm_bits=self.pcm_bits,
            storage_opus_probe_every=self.storage_opus_probe_every,
            storage_opus_compression_level=self.storage_opus_compression_level,
        )


@dataclass
class MossTTSSampleProvider:
    provider: MossTTSProvider
    reference_seconds: float | None
    device: str
    audio_format: str = DEFAULT_AUDIO_FORMAT
    pcm_bits: int = DEFAULT_PCM_BITS
    storage_opus_probe_every: int = 0
    storage_opus_compression_level: float = DEFAULT_STORAGE_OPUS_COMPRESSION_LEVEL
    sample_index: int = field(default=0, init=False)
    _opus_probe_available: bool = field(default=True, init=False)

    def __call__(self, sample: Sample) -> Sample:
        output, metric = self._sample_with_metric(sample, self.sample_index)
        self._write_metrics([metric])
        return output

    def call_batch(self, samples: Sequence[Sample]) -> list[Sample]:
        started_at_unix = time.time()
        materialized: list[tuple[Sample, dict[str, object]]] = []
        try:
            for offset, sample in enumerate(samples):
                materialized.append(
                    self._sample_with_metric(sample, self.sample_index + offset)
                )
        except Exception as error:
            write_tts_event_best_effort(
                "batch_failed",
                {
                    "device": self.device,
                    "started_at_unix": started_at_unix,
                    "ended_at_unix": time.time(),
                    "batch_size": len(samples),
                    "completed_sample_count": len(materialized),
                    "error_type": type(error).__name__,
                },
            )
            raise
        self._write_metrics([metric for _, metric in materialized])
        return [output for output, _ in materialized]

    def _sample_with_metric(
        self,
        sample: Sample,
        sample_index: int,
    ) -> tuple[Sample, dict[str, object]]:
        started_at_unix = time.time()
        started_at = time.perf_counter()
        source_text = cast(TextItem, sample[Role.SOURCE, Modality.TEXT])
        target_text = cast(TextItem, sample[Role.TARGET, Modality.TEXT])
        phase = "source"
        source_seconds: float | None = None
        target_seconds: float | None = None
        reference_prepare_seconds: float | None = None
        source_encode_seconds: float | None = None
        target_encode_seconds: float | None = None
        try:
            source_audio, source_seconds = self._timed_synthesize(
                source_text.views[TextView.TEXT],
                reference=None,
            )
            phase = "reference"
            reference_start = time.perf_counter()
            reference = reference_audio(source_audio, self.reference_seconds)
            reference_prepare_seconds = time.perf_counter() - reference_start
            phase = "target"
            target_audio, target_seconds = self._timed_synthesize(
                target_text.views[TextView.TEXT],
                reference=reference,
            )
            phase = "source_encode"
            source_file, source_encode_seconds = self._timed_encode(source_audio)
            phase = "target_encode"
            target_file, target_encode_seconds = self._timed_encode(target_audio)
        except Exception as error:
            failure: dict[str, object] = {
                "device": self.device,
                "phase": phase,
                "started_at_unix": started_at_unix,
                "ended_at_unix": time.time(),
                "seconds": time.perf_counter() - started_at,
                "error_type": type(error).__name__,
            }
            if source_seconds is not None:
                failure["source_seconds"] = source_seconds
            if reference_prepare_seconds is not None:
                failure["reference_prepare_seconds"] = reference_prepare_seconds
            if target_seconds is not None:
                failure["target_seconds"] = target_seconds
            if source_encode_seconds is not None:
                failure["source_encode_seconds"] = source_encode_seconds
            if target_encode_seconds is not None:
                failure["target_encode_seconds"] = target_encode_seconds
            write_tts_event_best_effort("sample_failed", failure)
            raise
        output: Sample = {
            (Role.SOURCE, Modality.TEXT): source_text,
            (Role.TARGET, Modality.TEXT): target_text,
            (Role.SOURCE, Modality.AUDIO): source_file,
            (Role.TARGET, Modality.AUDIO): target_file,
        }
        probe_opus = self._opus_probe_available and should_probe_opus(
            source_text.views[TextView.TEXT],
            target_text.views[TextView.TEXT],
            sample_index=sample_index,
            every=self.storage_opus_probe_every,
        )
        source_audio_metric = audio_metric(
            source_audio,
            flac_bytes=_file_payload_size(source_file),
            pcm_bits=self.pcm_bits,
            probe_opus=probe_opus,
            opus_compression_level=self.storage_opus_compression_level,
        )
        target_audio_metric = audio_metric(
            target_audio,
            flac_bytes=_file_payload_size(target_file),
            pcm_bits=self.pcm_bits,
            probe_opus=probe_opus,
            opus_compression_level=self.storage_opus_compression_level,
        )
        if probe_opus and (
            storage_probe_failed(source_audio_metric)
            or storage_probe_failed(target_audio_metric)
        ):
            self._opus_probe_available = False
        total_seconds = time.perf_counter() - started_at
        metric: dict[str, object] = {
            "started_at_unix": started_at_unix,
            "ended_at_unix": time.time(),
            "source_text_chars": len(source_text.views[TextView.TEXT]),
            "target_text_chars": len(target_text.views[TextView.TEXT]),
            "source_seconds": source_seconds,
            "target_seconds": target_seconds,
            "reference_prepare_seconds": reference_prepare_seconds,
            "source_encode_seconds": source_encode_seconds,
            "target_encode_seconds": target_encode_seconds,
            "total_seconds": total_seconds,
            "source_audio": source_audio_metric,
            "target_audio": target_audio_metric,
        }
        return output, metric

    def _timed_synthesize(
        self,
        text: str,
        *,
        reference: AudioItem | None,
    ) -> tuple[AudioItem, float]:
        started_at = time.perf_counter()
        audio = self._synthesize(text, reference=reference)
        return audio, time.perf_counter() - started_at

    def _timed_encode(self, item: AudioItem) -> tuple[AudioItem, float]:
        started_at = time.perf_counter()
        encoded = encode_audio_file(
            item,
            audio_format=self.audio_format,
            pcm_bits=self.pcm_bits,
        )
        return encoded, time.perf_counter() - started_at

    def _synthesize(self, text: str, *, reference: AudioItem | None) -> AudioItem:
        views: dict[Any, Any] = {TextView.TEXT: text}
        reference_role = None
        if reference is not None:
            views.update(reference.views)
            reference_role = Role.SOURCE
        previous_role = self.provider.reference_role
        self.provider.reference_role = reference_role
        try:
            return self.provider(views)
        finally:
            self.provider.reference_role = previous_role

    def _write_metrics(self, metrics: Sequence[dict[str, object]]) -> None:
        metrics_dir = os.environ.get(TTS_METRICS_DIR_ENV)
        if metrics_dir is None or not metrics:
            return
        path = Path(metrics_dir)
        path.mkdir(parents=True, exist_ok=True)
        metric_path = path / (
            f"provider_{safe_segment(self.device)}_{os.getpid()}.jsonl"
        )
        rows = [
            {
                "process_id": os.getpid(),
                "device": self.device,
                "sample_index": self.sample_index + offset,
                **metric,
            }
            for offset, metric in enumerate(metrics)
        ]
        with metric_path.open("a", encoding="utf-8") as handle:
            handle.writelines(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
            )
        self.sample_index += len(rows)


@dataclass(frozen=True)
class MossTTSFactory:
    config: MossTTSConfig
    reference_role: Role | None

    def __call__(self, device: str) -> MossTTSProvider:
        started_at = time.perf_counter()
        write_tts_event("provider_load_started", {"device": device})
        try:
            provider = MossTTSProvider(
                resolve_pretrained_source(self.config.model, self.config),
                options=tts_options(self.config),
                reference_role=self.reference_role,
                cache_dir=self.config.hf_home,
                codec_model=resolve_pretrained_source(
                    self.config.codec_model,
                    self.config,
                ),
                device=device if device != "cpu" else None,
                local_files_only=self.config.local_files_only,
                trust_remote_code=self.config.trust_remote_code,
                dtype=self.config.dtype,
                attn_implementation=self.config.attn_implementation,
                runtime_kwargs=tts_runtime_kwargs(self.config),
            )
        except Exception as error:
            write_tts_event_best_effort(
                "provider_load_failed",
                {
                    "device": device,
                    "seconds": time.perf_counter() - started_at,
                    "error_type": type(error).__name__,
                },
            )
            raise
        write_tts_event(
            "provider_loaded",
            {
                "device": device,
                "seconds": time.perf_counter() - started_at,
                "model": self.config.model,
                "codec_model": self.config.codec_model,
            },
        )
        return provider


def limited_wmt19_samples(
    *,
    split: str,
    source_lang: str,
    target_lang: str,
    offset: int,
    limit: int,
) -> Iterable[Sample]:
    dataset = AnyDataset.preset(
        Preset.WMT19,
        split=split,
        source_lang=source_lang,
        target_lang=target_lang,
    )
    yield from islice(dataset, offset, offset + limit)


def reference_audio(item: AudioItem, seconds: float | None) -> AudioItem:
    if seconds is None:
        return item
    if AudioView.WAVEFORM not in item.views:
        raise ValueError("target TTS reference trimming requires waveform audio.")
    waveform, sample_rate = item.views[AudioView.WAVEFORM]
    sample_count = int(round(seconds * int(sample_rate)))
    clipped = torch.as_tensor(waveform)[..., :sample_count]
    return AudioItem(
        views={AudioView.WAVEFORM: (clipped, int(sample_rate))},
        meta={
            **item.meta,
            AudioMeta.DURATION: float(clipped.shape[-1]) / float(sample_rate),
        },
    )


def store_dataset(path: Path, split: str) -> AnyDataset:
    return AnyDataset(Spec(source=Source.STORE, path=str(path), split=split))


def tts_metrics_dir(config: TTSPrepareConfig) -> Path:
    return config.reports_dir / "tts_sample_metrics" / (
        f"run-{int(time.time())}-{os.getpid()}"
    )


def with_efficiency(
    stage: Stage,
    gpu: dict[str, object],
    sample_metrics: dict[str, object],
    storage: dict[str, object] | None = None,
) -> Stage:
    result: dict[str, object] = {
        **stage,
        "gpu": gpu,
        "sample_metrics": sample_metrics,
    }
    if storage is not None:
        result["storage"] = storage
    return cast(
        Stage,
        result,
    )


def tts_efficiency_summary(
    gpu: GpuTelemetry,
    metrics_dir: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    sample_metrics = tts_sample_metrics_summary(metrics_dir)
    overall = gpu.summary()
    gpu_summary: dict[str, object] = {"overall": overall}
    csv_path = overall.get("csv_path")
    if isinstance(csv_path, str):
        for phase in ("generation", "materialization"):
            window = sample_metrics.get(f"{phase}_window")
            if not isinstance(window, dict):
                continue
            started_at = window.get("started_at_unix")
            ended_at = window.get("ended_at_unix")
            if not isinstance(started_at, (int, float)) or isinstance(
                started_at,
                bool,
            ):
                continue
            gpu_summary[phase] = summarize_gpu_csv(
                Path(csv_path),
                started_at_unix=float(started_at),
                ended_at_unix=float(ended_at)
                if isinstance(ended_at, (int, float)) and not isinstance(ended_at, bool)
                else None,
            )
    return gpu_summary, sample_metrics


def write_tts_failure_report(
    config: TTSPrepareConfig,
    gpu: GpuTelemetry,
    metrics_dir: Path,
    error: Exception,
    *,
    storage: StorageProjectionMonitor | None = None,
    end_to_end_seconds: float,
    snapshot_seconds: float | None,
) -> None:
    gpu_summary, sample_metrics = tts_efficiency_summary(gpu, metrics_dir)
    sample_metrics = with_lifecycle_metrics(
        sample_metrics,
        end_to_end_seconds=end_to_end_seconds,
        snapshot_seconds=snapshot_seconds,
    )
    report: dict[str, object] = {
        "error": {
            "type": type(error).__name__,
            "message": str(error),
        },
        "gpu": gpu_summary,
        "sample_metrics": sample_metrics,
    }
    if storage is not None:
        report["storage"] = storage.summary()
    write_json(config.reports_dir / "prepare_tts_failure.json", report)


def write_tts_failure_report_best_effort(
    config: TTSPrepareConfig,
    gpu: GpuTelemetry,
    metrics_dir: Path,
    error: Exception,
    *,
    storage: StorageProjectionMonitor | None = None,
    end_to_end_seconds: float,
    snapshot_seconds: float | None,
) -> None:
    try:
        write_tts_failure_report(
            config,
            gpu,
            metrics_dir,
            error,
            storage=storage,
            end_to_end_seconds=end_to_end_seconds,
            snapshot_seconds=snapshot_seconds,
        )
    except Exception as report_error:
        print(
            f"failed to write WMT19 TTS failure telemetry: {report_error}",
            file=sys.stderr,
        )


def with_lifecycle_metrics(
    sample_metrics: dict[str, object],
    *,
    end_to_end_seconds: float,
    snapshot_seconds: float | None,
) -> dict[str, object]:
    result = {
        **sample_metrics,
        "end_to_end_seconds": end_to_end_seconds,
    }
    if snapshot_seconds is not None:
        result["snapshot_seconds"] = snapshot_seconds
    sample_count = result.get("sample_count")
    if (
        isinstance(sample_count, int)
        and not isinstance(sample_count, bool)
        and sample_count > 0
        and end_to_end_seconds > 0
    ):
        result["sample_pairs_per_end_to_end_second"] = (
            sample_count / end_to_end_seconds
        )
    return result


def tts_sample_metrics_summary(metrics_dir: Path) -> dict[str, object]:
    sample_files = sorted(metrics_dir.glob("provider_*.jsonl")) if metrics_dir.exists() else []
    event_files = sorted(metrics_dir.glob("events_*.jsonl")) if metrics_dir.exists() else []
    files = [*sample_files, *event_files]
    if not files:
        return {
            "available": False,
            "metrics_dir": str(metrics_dir),
            "files": 0,
            "sample_files": 0,
            "event_files": 0,
            "sample_count": 0,
        }

    accumulators: dict[str, list[float]] = {
        "source_seconds": [],
        "target_seconds": [],
        "reference_prepare_seconds": [],
        "source_encode_seconds": [],
        "target_encode_seconds": [],
        "total_seconds": [],
        "source_audio_duration_seconds": [],
        "target_audio_duration_seconds": [],
        "source_audio_storage_probe_seconds": [],
        "target_audio_storage_probe_seconds": [],
        "source_text_chars": [],
        "target_text_chars": [],
    }
    sample_devices: set[str] = set()
    sample_started_timestamps: list[float] = []
    sample_ended_timestamps: list[float] = []
    provider_load_seconds: list[float] = []
    provider_loaded_timestamps: list[float] = []
    provider_devices: set[str] = set()
    provider_load_started = 0
    provider_load_completed = 0
    provider_load_failed = 0
    failed_sample_started_timestamps: list[float] = []
    failed_sample_ended_timestamps: list[float] = []
    failed_sample_seconds: list[float] = []
    failed_source_seconds: list[float] = []
    failed_reference_prepare_seconds: list[float] = []
    failed_sample_phases: dict[str, int] = {}
    failed_batch_started_timestamps: list[float] = []
    failed_batch_ended_timestamps: list[float] = []
    failed_batch_sizes: list[float] = []
    failed_batch_completed_samples: list[float] = []
    materialization_ended_timestamps: list[float] = []
    sample_count = 0
    for file in sample_files:
        with file.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue
                sample_count += 1
                device = row.get("device")
                if isinstance(device, str):
                    sample_devices.add(device)
                _append_number(
                    sample_started_timestamps,
                    row.get("started_at_unix"),
                )
                _append_number(
                    sample_ended_timestamps,
                    row.get("ended_at_unix"),
                )
                _append_number(accumulators["source_seconds"], row.get("source_seconds"))
                _append_number(accumulators["target_seconds"], row.get("target_seconds"))
                _append_number(
                    accumulators["reference_prepare_seconds"],
                    row.get("reference_prepare_seconds"),
                )
                _append_number(
                    accumulators["source_encode_seconds"],
                    row.get("source_encode_seconds"),
                )
                _append_number(
                    accumulators["target_encode_seconds"],
                    row.get("target_encode_seconds"),
                )
                _append_number(accumulators["total_seconds"], row.get("total_seconds"))
                _append_number(
                    accumulators["source_text_chars"],
                    row.get("source_text_chars"),
                )
                _append_number(
                    accumulators["target_text_chars"],
                    row.get("target_text_chars"),
                )
                source_audio = row.get("source_audio")
                if isinstance(source_audio, dict):
                    _append_number(
                        accumulators["source_audio_duration_seconds"],
                        source_audio.get("duration_seconds"),
                    )
                    source_storage = source_audio.get("storage")
                    if isinstance(source_storage, dict):
                        _append_number(
                            accumulators["source_audio_storage_probe_seconds"],
                            source_storage.get("opus_probe_seconds"),
                        )
                target_audio = row.get("target_audio")
                if isinstance(target_audio, dict):
                    _append_number(
                        accumulators["target_audio_duration_seconds"],
                        target_audio.get("duration_seconds"),
                    )
                    target_storage = target_audio.get("storage")
                    if isinstance(target_storage, dict):
                        _append_number(
                            accumulators["target_audio_storage_probe_seconds"],
                            target_storage.get("opus_probe_seconds"),
                        )
    for file in event_files:
        with file.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue
                event = row.get("event")
                if event == "provider_load_started":
                    device = row.get("device")
                    if isinstance(device, str):
                        provider_devices.add(device)
                    provider_load_started += 1
                elif event == "provider_loaded":
                    device = row.get("device")
                    if isinstance(device, str):
                        provider_devices.add(device)
                    provider_load_completed += 1
                    _append_number(provider_load_seconds, row.get("seconds"))
                    _append_number(
                        provider_loaded_timestamps,
                        row.get("timestamp_unix"),
                    )
                elif event == "provider_load_failed":
                    device = row.get("device")
                    if isinstance(device, str):
                        provider_devices.add(device)
                    provider_load_failed += 1
                    _append_number(provider_load_seconds, row.get("seconds"))
                elif event == "sample_failed":
                    _append_number(
                        failed_sample_started_timestamps,
                        row.get("started_at_unix"),
                    )
                    _append_number(
                        failed_sample_ended_timestamps,
                        row.get("ended_at_unix"),
                    )
                    _append_number(failed_sample_seconds, row.get("seconds"))
                    _append_number(
                        failed_source_seconds,
                        row.get("source_seconds"),
                    )
                    _append_number(
                        failed_reference_prepare_seconds,
                        row.get("reference_prepare_seconds"),
                    )
                    phase = row.get("phase")
                    if isinstance(phase, str):
                        failed_sample_phases[phase] = (
                            failed_sample_phases.get(phase, 0) + 1
                        )
                elif event == "batch_failed":
                    _append_number(
                        failed_batch_started_timestamps,
                        row.get("started_at_unix"),
                    )
                    _append_number(
                        failed_batch_ended_timestamps,
                        row.get("ended_at_unix"),
                    )
                    _append_number(failed_batch_sizes, row.get("batch_size"))
                    _append_number(
                        failed_batch_completed_samples,
                        row.get("completed_sample_count"),
                    )
                elif event in {"materialization_completed", "materialization_failed"}:
                    _append_number(
                        materialization_ended_timestamps,
                        row.get("timestamp_unix"),
                    )
    summary: dict[str, object] = {
        "available": True,
        "metrics_dir": str(metrics_dir),
        "files": len(files),
        "sample_files": len(sample_files),
        "event_files": len(event_files),
        "sample_count": sample_count,
        "sample_devices": sorted(sample_devices),
        "provider_load": {
            "started_count": provider_load_started,
            "completed_count": provider_load_completed,
            "failed_count": provider_load_failed,
            "devices": sorted(provider_devices),
            "seconds": numeric_stats(provider_load_seconds),
        },
        "failed_sample_attempts": {
            "count": len(failed_sample_ended_timestamps),
            "phases": dict(sorted(failed_sample_phases.items())),
            "seconds": numeric_stats(failed_sample_seconds),
            "completed_source_seconds": numeric_stats(failed_source_seconds),
            "completed_reference_prepare_seconds": numeric_stats(
                failed_reference_prepare_seconds
            ),
        },
        "failed_batch_attempts": {
            "count": len(failed_batch_ended_timestamps),
            "batch_size": numeric_stats(failed_batch_sizes),
            "discarded_completed_samples": numeric_stats(
                failed_batch_completed_samples
            ),
        },
    }
    for name, values in accumulators.items():
        summary[name] = numeric_stats(values)
    source_seconds = sum(accumulators["source_seconds"])
    target_seconds = sum(accumulators["target_seconds"])
    source_audio_seconds = sum(accumulators["source_audio_duration_seconds"])
    target_audio_seconds = sum(accumulators["target_audio_duration_seconds"])
    output_audio_seconds = source_audio_seconds + target_audio_seconds
    storage_probe_seconds = sum(
        accumulators["source_audio_storage_probe_seconds"]
        + accumulators["target_audio_storage_probe_seconds"]
    )
    summary["storage_probe_seconds"] = storage_probe_seconds
    encode_seconds = sum(
        accumulators["source_encode_seconds"]
        + accumulators["target_encode_seconds"]
    )
    summary["encode_seconds"] = encode_seconds
    provider_seconds = sum(accumulators["total_seconds"])
    if provider_seconds > 0:
        summary["encode_share_of_provider_seconds"] = encode_seconds / provider_seconds
        summary["storage_probe_share_of_provider_seconds"] = (
            storage_probe_seconds / provider_seconds
        )
    derived_field_counts = {
        name: len(accumulators[name])
        for name in (
            "source_seconds",
            "target_seconds",
            "source_audio_duration_seconds",
            "target_audio_duration_seconds",
        )
    }
    derived_metrics_available = sample_count > 0 and all(
        count == sample_count for count in derived_field_counts.values()
    )
    summary["derived_metrics_available"] = derived_metrics_available
    if not derived_metrics_available:
        summary["derived_metrics_reason"] = (
            "no completed samples" if sample_count == 0 else "incomplete timing or waveform metrics"
        )
        summary["derived_metric_counts"] = derived_field_counts
        output_audio_seconds = 0.0
    else:
        summary["output_audio_seconds"] = output_audio_seconds
        if source_audio_seconds > 0:
            summary["source_rtf"] = source_seconds / source_audio_seconds
        if target_audio_seconds > 0:
            summary["target_rtf"] = target_seconds / target_audio_seconds
        if output_audio_seconds > 0:
            summary["synthesis_rtf"] = (source_seconds + target_seconds) / output_audio_seconds

    generation_started_timestamps = (
        sample_started_timestamps
        + failed_sample_started_timestamps
        + failed_batch_started_timestamps
    )
    generation_started_at = (
        min(generation_started_timestamps) if generation_started_timestamps else None
    )
    generation_ended_timestamps = (
        sample_ended_timestamps
        + failed_sample_ended_timestamps
        + failed_batch_ended_timestamps
    )
    generation_ended_at = (
        max(generation_ended_timestamps) if generation_ended_timestamps else None
    )
    generation_window = time_window(generation_started_at, generation_ended_at)
    if generation_window is not None:
        summary["generation_window"] = generation_window
        generation_seconds = generation_window.get("wall_seconds")
        if isinstance(generation_seconds, float) and generation_seconds > 0:
            summary["sample_pairs_per_generation_second"] = sample_count / generation_seconds
            if output_audio_seconds > 0:
                summary["audio_seconds_per_generation_second"] = (
                    output_audio_seconds / generation_seconds
                )
                summary["generation_wall_rtf"] = generation_seconds / output_audio_seconds

    materialization_started_at = generation_started_at
    if materialization_started_at is None and provider_loaded_timestamps:
        materialization_started_at = min(provider_loaded_timestamps)
    materialization_ended_at = generation_ended_at
    if materialization_ended_timestamps:
        materialization_ended_at = max(materialization_ended_timestamps)
    materialization_window = time_window(
        materialization_started_at,
        materialization_ended_at,
    )
    if materialization_window is not None:
        summary["materialization_window"] = materialization_window
        materialization_seconds = materialization_window.get("wall_seconds")
        if isinstance(materialization_seconds, float) and materialization_seconds > 0:
            summary["sample_pairs_per_materialization_second"] = (
                sample_count / materialization_seconds
            )
            if output_audio_seconds > 0:
                summary["audio_seconds_per_materialization_second"] = (
                    output_audio_seconds / materialization_seconds
                )
                summary["materialization_wall_rtf"] = materialization_seconds / output_audio_seconds
            generation_seconds = (
                generation_window.get("wall_seconds")
                if generation_window is not None
                else None
            )
            if (
                isinstance(generation_seconds, float)
                and materialization_seconds >= generation_seconds
            ):
                summary["post_generation_materialization_seconds"] = (
                    materialization_seconds - generation_seconds
                )
    return summary


def should_probe_opus(
    source_text: str,
    target_text: str,
    *,
    sample_index: int,
    every: int,
) -> bool:
    if every <= 0:
        return False
    if sample_index < _STORAGE_OPUS_WARMUP_PAIRS:
        return True
    digest = hashlib.sha256(
        source_text.encode("utf-8") + b"\0" + target_text.encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") % every == 0


def storage_probe_failed(metric: dict[str, object]) -> bool:
    storage = metric.get("storage")
    return isinstance(storage, dict) and isinstance(
        storage.get("opus_probe_error"),
        str,
    )


def _file_payload_size(item: AudioItem) -> int:
    value = item.views.get(AudioView.FILE)
    if not isinstance(value, FileBytes):
        raise TypeError("WMT19 TTS encoded audio must contain FileBytes.")
    if value.suffix != ".flac":
        raise ValueError("WMT19 TTS encoded audio must use the .flac suffix.")
    return len(value.data)


def audio_metric(
    item: AudioItem,
    *,
    flac_bytes: int,
    pcm_bits: int,
    probe_opus: bool = False,
    opus_compression_level: float = DEFAULT_STORAGE_OPUS_COMPRESSION_LEVEL,
) -> dict[str, object]:
    value = item.views.get(AudioView.WAVEFORM)
    if not isinstance(value, tuple) or len(value) != 2:
        return {"has_waveform": False}
    waveform, sample_rate = value
    tensor = torch.as_tensor(waveform)
    sample_rate_int = int(sample_rate)
    sample_count = int(tensor.shape[-1])
    return {
        "has_waveform": True,
        "shape": list(tensor.shape),
        "sample_rate": sample_rate_int,
        "sample_count": sample_count,
        "duration_seconds": sample_count / float(sample_rate_int),
        "storage": audio_storage_metric(
            tensor,
            sample_rate_int,
            flac_bytes=flac_bytes,
            pcm_bits=pcm_bits,
            probe_opus=probe_opus,
            opus_compression_level=opus_compression_level,
        ),
    }


def write_tts_event(event: str, payload: dict[str, object]) -> None:
    metrics_dir = os.environ.get(TTS_METRICS_DIR_ENV)
    if metrics_dir is None:
        return
    path = Path(metrics_dir)
    path.mkdir(parents=True, exist_ok=True)
    event_path = path / f"events_{os.getpid()}.jsonl"
    row = {
        "event": event,
        "process_id": os.getpid(),
        "timestamp_unix": time.time(),
        **payload,
    }
    with event_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_tts_event_best_effort(
    event: str,
    payload: dict[str, object],
) -> None:
    try:
        write_tts_event(event, payload)
    except Exception as error:
        print(
            f"failed to write WMT19 TTS {event} telemetry: {error}",
            file=sys.stderr,
        )


def _append_number(values: list[float], value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return
    values.append(float(value))


def numeric_stats(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "count": float(len(values)),
        "sum": sum(values),
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
    }


def time_window(
    started_at_unix: float | None,
    ended_at_unix: float | None,
) -> dict[str, float | None] | None:
    if started_at_unix is None:
        return None
    wall_seconds = None
    if ended_at_unix is not None and ended_at_unix > started_at_unix:
        wall_seconds = ended_at_unix - started_at_unix
    return {
        "started_at_unix": started_at_unix,
        "ended_at_unix": ended_at_unix,
        "wall_seconds": wall_seconds,
    }


def safe_segment(value: str) -> str:
    safe = "".join(
        char if char.isalnum() or char in {"-", "_"} else "_"
        for char in value
    )
    return safe or "device"


def tts_input_id(config: TTSPrepareConfig) -> str:
    return (
        f"{config.dataset_id}:split={config.split}:"
        f"source={config.source_lang}:target={config.target_lang}:"
        f"offset={config.offset}:limit={config.limit}"
    )


def validate_text_store(path: Path, config: TTSPrepareConfig) -> None:
    expected = tts_input_id(config)
    actual = read_store_manifest(path).provenance.get(INPUT_PROVENANCE_KEY)
    if actual != expected:
        raise ValueError(
            f"WMT19 TTS text store input mismatch at {path}: "
            f"expected {expected!r}, got {actual!r}."
        )


def validate_tts_store(path: Path, config: TTSPrepareConfig) -> None:
    manifest = read_store_manifest(path)
    expected = {
        INPUT_PROVENANCE_KEY: tts_input_id(config),
        PROVIDER_PROVENANCE_KEY: moss_tts_provider_id(
            config.moss,
            config.tts_reference_seconds,
            audio_format=config.audio_format,
            pcm_bits=config.pcm_bits,
        ),
    }
    actual = dict(manifest.provenance)
    if actual != expected:
        raise ValueError(
            f"WMT19 TTS ready store contract mismatch at {path}: expected "
            f"{expected!r}, got {actual!r}. Existing waveform or differently "
            "encoded stores cannot be reused or resumed in place; choose a new "
            "--root/staging path and rebuild the base store."
        )


def moss_tts_provider_id(
    config: MossTTSConfig,
    reference_seconds: float | None,
    *,
    audio_format: str,
    pcm_bits: int,
) -> str:
    reference = "full" if reference_seconds is None else f"{reference_seconds:g}s"
    return (
        f"moss-tts:model={config.model}:codec={config.codec_model}:"
        f"reference={reference}:sample_rate={config.sample_rate}:"
        f"max_new_tokens={config.max_new_tokens}:temperature={config.temperature}:"
        f"top_p={config.top_p}:seed={config.seed}:do_sample={config.do_sample}:"
        f"audio_format={audio_format}:pcm_bits={pcm_bits}"
    )


def tts_options(config: MossTTSConfig) -> TTSOptions:
    kwargs: dict[str, Any] = {
        "sample_rate": config.sample_rate,
        "max_new_tokens": config.max_new_tokens,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "seed": config.seed,
    }
    return TTSOptions(**{key: value for key, value in kwargs.items() if value is not None})


def tts_runtime_kwargs(config: MossTTSConfig) -> dict[str, object]:
    output: dict[str, object] = {"do_sample": config.do_sample}
    return {key: value for key, value in output.items() if value is not None}


def resolve_pretrained_source(source: str, config: MossTTSConfig) -> str:
    path = Path(source).expanduser()
    if path.exists() or not config.local_files_only:
        return str(path) if path.exists() else source

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return source

    return snapshot_download(
        source,
        cache_dir=str(config.hf_home / "hub"),
        local_files_only=True,
    )


def inspect_sample(path: Path, split: str) -> dict[str, Any]:
    dataset = moss_tts_dataset.waveform(
        root=path.parent,
        split=split,
    ).filter(None).load()
    sample = dataset[0]
    output: dict[str, Any] = {}
    for role in (Role.SOURCE, Role.TARGET):
        text = cast(TextItem, sample[role, Modality.TEXT])
        audio = cast(AudioItem, sample[role, Modality.AUDIO])
        waveform, sample_rate = audio.views[AudioView.WAVEFORM]
        output[role.value] = {
            "text": text.views[TextView.TEXT],
            "sample_rate": int(sample_rate),
            "waveform_shape": list(torch.as_tensor(waveform).shape),
        }
    return output


def config_from_args(args: argparse.Namespace) -> TTSPrepareConfig:
    root = resolve_root(args.root)
    audio_format = _audio_format(args.audio_format)
    pcm_bits = _pcm_bits(args.pcm_bits)
    max_shard_bytes = _max_shard_bytes(args.max_shard_bytes)
    tts_reference_seconds = _positive_optional_float(
        "--tts-reference-seconds",
        args.tts_reference_seconds,
    )
    storage_log_interval = _non_negative_float(
        "--storage-log-interval",
        args.storage_log_interval,
    )
    storage_ema_alpha = _positive_unit_float(
        "--storage-ema-alpha",
        args.storage_ema_alpha,
    )
    storage_opus_probe_every = _non_negative_int(
        "--storage-opus-probe-every",
        args.storage_opus_probe_every,
    )
    storage_opus_compression_level = _unit_float(
        "--storage-opus-compression-level",
        args.storage_opus_compression_level,
    )
    return TTSPrepareConfig(
        root=root,
        tts_store=root / TTS_STORE_DIR,
        reports_dir=root / "reports",
        split=args.split,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        offset=args.offset,
        limit=args.limit,
        cleanup_work=args.cleanup_work,
        dataset_id=args.dataset_id,
        devices=args.devices,
        max_shard_samples=args.max_shard_samples,
        max_shard_bytes=max_shard_bytes,
        audio_format=audio_format,
        pcm_bits=pcm_bits,
        tts_batch_size=args.tts_batch_size,
        tts_commit_samples=args.tts_commit_samples,
        tts_write_workers=args.tts_write_workers,
        max_new_samples=args.max_new_samples,
        snapshot_store=args.snapshot_store,
        snapshot_only=args.snapshot_only,
        tts_reference_seconds=tts_reference_seconds,
        gpu_sample_interval=args.gpu_sample_interval,
        storage_log_interval=storage_log_interval,
        storage_ema_alpha=storage_ema_alpha,
        storage_opus_probe_every=storage_opus_probe_every,
        storage_opus_compression_level=storage_opus_compression_level,
        hf_endpoint=args.hf_endpoint,
        moss=MossTTSConfig(
            model=args.moss_model,
            codec_model=args.moss_codec_model,
            hf_home=_env_path("HF_HOME", static_home() / "huggingface"),
            local_files_only=args.local_files_only,
            trust_remote_code=args.trust_remote_code,
            dtype=args.tts_dtype,
            attn_implementation=args.tts_attn_implementation,
            sample_rate=args.tts_sample_rate,
            max_new_tokens=args.tts_max_new_tokens,
            temperature=args.tts_temperature,
            top_p=args.tts_top_p,
            seed=args.tts_seed,
            do_sample=args.tts_do_sample,
        ),
    )


def configure_env(config: TTSPrepareConfig) -> None:
    config.root.mkdir(parents=True, exist_ok=True)
    if config.hf_endpoint is not None:
        os.environ["HF_ENDPOINT"] = config.hf_endpoint


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    if value is None:
        return default
    if not value:
        raise ValueError(f"{name} must not be empty.")
    return Path(value).expanduser()


def _positive_optional_float(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _audio_format(value: str) -> str:
    if value != "flac":
        raise ValueError("--audio-format currently only supports 'flac'.")
    return value


def _pcm_bits(value: int) -> int:
    if value not in {16, 24}:
        raise ValueError("--pcm-bits must be 16 or 24.")
    return value


def _max_shard_bytes(value: int) -> int | None:
    if value < 0:
        raise ValueError("--max-shard-bytes must be non-negative.")
    return None if value == 0 else value


def _non_negative_float(name: str, value: float) -> float:
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
    return value


def _positive_unit_float(name: str, value: float) -> float:
    if not 0 < value <= 1:
        raise ValueError(f"{name} must be greater than 0 and at most 1.")
    return value


def _unit_float(name: str, value: float) -> float:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1.")
    return value


def _non_negative_int(name: str, value: int) -> int:
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
    return value


def run_config(config: TTSPrepareConfig) -> dict[str, Any]:
    return {
        "root": str(config.root),
        "tts_store": str(config.tts_store),
        "split": config.split,
        "source_lang": config.source_lang,
        "target_lang": config.target_lang,
        "offset": config.offset,
        "limit": config.limit,
        "cleanup_work": config.cleanup_work,
        "devices": config.devices,
        "max_shard_samples": config.max_shard_samples,
        "max_shard_bytes": config.max_shard_bytes,
        "audio_format": config.audio_format,
        "pcm_bits": config.pcm_bits,
        "tts_batch_size": config.tts_batch_size,
        "tts_commit_samples": config.tts_commit_samples,
        "tts_write_workers": config.tts_write_workers,
        "max_new_samples": config.max_new_samples,
        "snapshot_store": str(config.snapshot_store)
        if config.snapshot_store is not None
        else None,
        "snapshot_only": config.snapshot_only,
        "tts_reference_seconds": config.tts_reference_seconds,
        "gpu_sample_interval": config.gpu_sample_interval,
        "storage_log_interval": config.storage_log_interval,
        "storage_ema_alpha": config.storage_ema_alpha,
        "storage_opus_probe_every": config.storage_opus_probe_every,
        "storage_opus_compression_level": config.storage_opus_compression_level,
        "moss_model": config.moss.model,
        "moss_codec_model": config.moss.codec_model,
        "first_sample": inspect_sample(config.tts_store, config.split)
        if is_ready_store(config.tts_store)
        else None,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the workspace WMT19 zh-en TTS dataset."
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--source-lang", default="zh")
    parser.add_argument("--target-lang", default="en")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument(
        "--cleanup-work",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--dataset-id", default=WMT19_TTS)
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--max-shard-samples", type=int, default=100_000)
    parser.add_argument(
        "--max-shard-bytes",
        type=int,
        default=DEFAULT_MAX_SHARD_BYTES,
        help="maximum payload bytes per shard; 0 disables the byte limit",
    )
    parser.add_argument(
        "--audio-format",
        default=DEFAULT_AUDIO_FORMAT,
        help="physical source/target audio payload format; currently only flac",
    )
    parser.add_argument(
        "--pcm-bits",
        type=int,
        default=DEFAULT_PCM_BITS,
        help="FLAC PCM bit depth: 16 or 24",
    )
    parser.add_argument("--tts-batch-size", type=int, default=1)
    parser.add_argument(
        "--tts-commit-samples",
        type=int,
        default=DEFAULT_TTS_COMMIT_SAMPLES,
    )
    parser.add_argument("--tts-write-workers", type=int, default=1)
    parser.add_argument("--max-new-samples", type=int, default=None)
    parser.add_argument("--snapshot-store", type=Path, default=None)
    parser.add_argument("--snapshot-only", action="store_true")
    parser.add_argument(
        "--gpu-sample-interval",
        type=float,
        default=5.0,
        help="seconds between nvidia-smi GPU utilization samples; <=0 disables sampling",
    )
    parser.add_argument(
        "--storage-log-interval",
        type=float,
        default=DEFAULT_STORAGE_LOG_INTERVAL,
        help="seconds between live WAV/FLAC/Opus projections; 0 writes only the final projection",
    )
    parser.add_argument(
        "--storage-ema-alpha",
        type=float,
        default=DEFAULT_STORAGE_EMA_ALPHA,
        help="EMA alpha for recent per-audio storage size",
    )
    parser.add_argument(
        "--storage-opus-probe-every",
        type=int,
        default=DEFAULT_STORAGE_OPUS_PROBE_EVERY,
        help="probe roughly one paired sample per N after warmup; 0 disables Opus probes",
    )
    parser.add_argument(
        "--storage-opus-compression-level",
        type=float,
        default=DEFAULT_STORAGE_OPUS_COMPRESSION_LEVEL,
        help="Ogg/Opus compression used by sparse size probes",
    )
    parser.add_argument(
        "--tts-reference-seconds",
        type=float,
        default=DEFAULT_TTS_REFERENCE_SECONDS,
    )
    parser.add_argument("--moss-model", default="OpenMOSS-Team/MOSS-TTS-v1.5")
    parser.add_argument("--moss-codec-model", default="OpenMOSS-Team/MOSS-Audio-Tokenizer")
    parser.add_argument("--tts-sample-rate", type=int, default=None)
    parser.add_argument("--tts-max-new-tokens", type=int, default=None)
    parser.add_argument("--tts-temperature", type=float, default=None)
    parser.add_argument("--tts-top-p", type=float, default=None)
    parser.add_argument("--tts-seed", type=int, default=None)
    parser.add_argument("--tts-do-sample", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--tts-dtype", default="auto")
    parser.add_argument("--tts-attn-implementation", default="sdpa")
    parser.add_argument("--hf-endpoint")
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
