"""Build the prepared WMT19 TTS store used by workspace dataset loaders.

The script turns each WMT19 text sample into one paired source/target audio
sample. Source audio is generated first and immediately used as the target TTS
reference for the same sample, so partial materialization can publish a dense
prefix without relying on separate source/target intermediate stores.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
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
from scripts.wmt19_tts.store import resolve_root
from zhuyin.datasets.wmt19.moss_tts import WMT19_TTS
from zhuyin.env import context, static_home

TTS_STORE_DIR = "base"
DEFAULT_TTS_REFERENCE_SECONDS = 8.0
DEFAULT_TTS_COMMIT_SAMPLES = 32
INPUT_PROVENANCE_KEY = "input_id"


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
    tts_batch_size: int
    tts_commit_samples: int
    tts_write_workers: int
    max_new_samples: int | None
    snapshot_store: Path | None
    snapshot_only: bool
    tts_reference_seconds: float | None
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
        return ready_stage("tts", config.tts_store)

    start = time.perf_counter()
    work = config.root / "work" / "base"
    text_store = work / "text"
    input_id = tts_input_id(config)
    dataset_factory = TextStoreFactory(text_store, config.split)
    provider_factory = MossTTSSampleFactory(
        config.moss,
        config.tts_reference_seconds,
    )
    materializer = SampleMaterializer(
        config.tts_store,
        split=config.split,
        max_shard_samples=config.max_shard_samples,
        batch_size=config.tts_batch_size,
        commit_samples=config.tts_commit_samples,
        write_workers=config.tts_write_workers,
        input_id=input_id,
        provider_id=moss_tts_provider_id(config.moss, config.tts_reference_seconds),
    )

    if config.snapshot_only:
        if not is_ready_store(text_store):
            raise ValueError(
                "--snapshot-only requires an existing ready text store: "
                f"{text_store}."
            )
        validate_text_store(text_store, config)
        snapshot = materializer.snapshot(
            cast(Path, config.snapshot_store),
            dataset_factory=dataset_factory,
            provider_factory=provider_factory,
        )
        return new_stage(
            "tts-snapshot",
            snapshot,
            seconds=time.perf_counter() - start,
            sample_count=store_sample_count(snapshot),
        )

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

    result = materializer.write(
        dataset_factory=dataset_factory,
        provider_factory=provider_factory,
        devices=config.devices,
        max_new_samples=config.max_new_samples,
        finalize=config.max_new_samples is None,
    )

    elapsed = time.perf_counter() - start
    if isinstance(result, MaterializationStatus):
        if config.snapshot_store is not None:
            snapshot = materializer.snapshot(
                config.snapshot_store,
                dataset_factory=dataset_factory,
                provider_factory=provider_factory,
            )
            stage = new_stage(
                "tts-snapshot",
                snapshot,
                seconds=elapsed,
                sample_count=store_sample_count(snapshot),
            )
        else:
            stage = {
                "name": "tts-progress",
                "path": str(result.output_dir),
                "reused": False,
                "seconds": elapsed,
                "sample_count": result.completed,
            }
    else:
        stage = new_stage(
            "tts",
            result,
            seconds=elapsed,
            sample_count=store_sample_count(result),
        )
    if config.cleanup_work:
        shutil.rmtree(work)
    return stage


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

    def __call__(self, device: str) -> MossTTSSampleProvider:
        return MossTTSSampleProvider(
            provider=MossTTSFactory(self.config, reference_role=None)(device),
            reference_seconds=self.reference_seconds,
        )


@dataclass
class MossTTSSampleProvider:
    provider: MossTTSProvider
    reference_seconds: float | None

    def __call__(self, sample: Sample) -> Sample:
        source_text = cast(TextItem, sample[Role.SOURCE, Modality.TEXT])
        target_text = cast(TextItem, sample[Role.TARGET, Modality.TEXT])
        source_audio = self._synthesize(
            source_text.views[TextView.TEXT],
            reference=None,
        )
        target_audio = self._synthesize(
            target_text.views[TextView.TEXT],
            reference=reference_audio(source_audio, self.reference_seconds),
        )
        return {
            (Role.SOURCE, Modality.TEXT): source_text,
            (Role.TARGET, Modality.TEXT): target_text,
            (Role.SOURCE, Modality.AUDIO): source_audio,
            (Role.TARGET, Modality.AUDIO): target_audio,
        }

    def call_batch(self, samples: Sequence[Sample]) -> list[Sample]:
        return [self(sample) for sample in samples]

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


@dataclass(frozen=True)
class MossTTSFactory:
    config: MossTTSConfig
    reference_role: Role | None

    def __call__(self, device: str) -> MossTTSProvider:
        return MossTTSProvider(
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


def moss_tts_provider_id(
    config: MossTTSConfig,
    reference_seconds: float | None,
) -> str:
    reference = "full" if reference_seconds is None else f"{reference_seconds:g}s"
    return (
        f"moss-tts:model={config.model}:codec={config.codec_model}:"
        f"reference={reference}:sample_rate={config.sample_rate}:"
        f"max_new_tokens={config.max_new_tokens}:temperature={config.temperature}:"
        f"top_p={config.top_p}:seed={config.seed}:do_sample={config.do_sample}"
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
    dataset = store_dataset(path, split)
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
    tts_reference_seconds = _positive_optional_float(
        "--tts-reference-seconds",
        args.tts_reference_seconds,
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
        tts_batch_size=args.tts_batch_size,
        tts_commit_samples=args.tts_commit_samples,
        tts_write_workers=args.tts_write_workers,
        max_new_samples=args.max_new_samples,
        snapshot_store=args.snapshot_store,
        snapshot_only=args.snapshot_only,
        tts_reference_seconds=tts_reference_seconds,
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
        "tts_batch_size": config.tts_batch_size,
        "tts_commit_samples": config.tts_commit_samples,
        "tts_write_workers": config.tts_write_workers,
        "max_new_samples": config.max_new_samples,
        "snapshot_store": str(config.snapshot_store)
        if config.snapshot_store is not None
        else None,
        "snapshot_only": config.snapshot_only,
        "tts_reference_seconds": config.tts_reference_seconds,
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
