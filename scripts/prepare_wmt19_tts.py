"""Build the prepared WMT19 TTS stores used by workspace dataset loaders.

The script turns WMT19 text samples into source/target TTS audio stores. LongCat
codec materialization and speech-quality filtering are separate jobs.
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

if __package__:
    from ._wmt19_tts_io import (
        Stage,
        is_ready_store,
        ready_stage,
        store_sample_count,
        write_json,
    )
    from ._wmt19_tts_io import (
        stage as new_stage,
    )
    from ._wmt19_tts_store import resolve_root
else:
    from _wmt19_tts_io import (
        Stage,
        is_ready_store,
        ready_stage,
        store_sample_count,
        write_json,
    )
    from _wmt19_tts_io import (
        stage as new_stage,
    )
    from _wmt19_tts_store import resolve_root
from anydataset import AnyDataset, Preset
from anydataset.dataset import MapStyleABC
from anydataset.provider.moss_tts import MossTTSProvider
from anydataset.store import DatasetWriter, ModalityMaterializer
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

from zhuyin.datasets.wmt19.moss_tts import WMT19_TTS
from zhuyin.env import context, static_home

TTS_STORE_DIR = "base"
DEFAULT_TTS_REFERENCE_SECONDS = 8.0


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
    tts_reference_seconds: float | None
    hf_endpoint: str | None
    moss: MossTTSConfig


def write_tts_store(config: TTSPrepareConfig) -> Stage:
    if is_ready_store(config.tts_store):
        return ready_stage("tts", config.tts_store)

    start = time.perf_counter()
    work = config.root / "work" / "base"
    text_store = work / "text"
    source_audio_store = work / "source-audio"
    target_audio_store = work / target_audio_store_name(config.tts_reference_seconds)

    if not is_ready_store(text_store):
        DatasetWriter(
            text_store,
            dataset_id=config.dataset_id,
            split=config.split,
            max_shard_samples=config.max_shard_samples,
        ).write(
            limited_wmt19_samples(
                split=config.split,
                source_lang=config.source_lang,
                target_lang=config.target_lang,
                offset=config.offset,
                limit=config.limit,
            )
        )

    if not is_ready_store(source_audio_store):
        ModalityMaterializer(
            source_audio_store,
            split=config.split,
            max_shard_samples=config.max_shard_samples,
            batch_size=config.tts_batch_size,
        ).write(
            dataset_factory=RoleTextStoreFactory(text_store, config.split, Role.SOURCE),
            provider_factory=MossTTSFactory(config.moss, reference_role=None),
            devices=config.devices,
        )

    if not is_ready_store(target_audio_store):
        ModalityMaterializer(
            target_audio_store,
            split=config.split,
            max_shard_samples=config.max_shard_samples,
            batch_size=config.tts_batch_size,
        ).write(
            dataset_factory=TargetTextWithSourceAudioFactory(
                text_store,
                source_audio_store,
                config.split,
                config.tts_reference_seconds,
            ),
            provider_factory=MossTTSFactory(config.moss, reference_role=Role.SOURCE),
            devices=config.devices,
        )

    DatasetWriter(
        config.tts_store,
        dataset_id=config.dataset_id,
        split=config.split,
        max_shard_samples=config.max_shard_samples,
    ).write(
        PreparedTTSDataset(
            text=store_dataset(text_store, config.split),
            source_audio=store_dataset(source_audio_store, config.split),
            target_audio=store_dataset(target_audio_store, config.split),
        )
    )
    stage = new_stage(
        "tts",
        config.tts_store,
        seconds=time.perf_counter() - start,
        sample_count=store_sample_count(config.tts_store),
    )
    if config.cleanup_work:
        shutil.rmtree(work)
    return stage


@dataclass(frozen=True)
class RoleTextStoreFactory:
    path: Path
    split: str
    role: Role

    def __call__(self) -> RoleTextDataset:
        return RoleTextDataset(store_dataset(self.path, self.split), self.role)


@dataclass(frozen=True)
class TargetTextWithSourceAudioFactory:
    text: Path
    audio: Path
    split: str
    reference_seconds: float | None

    def __call__(self) -> RoleTextDataset:
        dataset = TargetTextWithSourceAudioDataset(
            text=store_dataset(self.text, self.split),
            source_audio=store_dataset(self.audio, self.split),
        )
        return RoleTextDataset(dataset, Role.TARGET, self.reference_seconds)


@dataclass(frozen=True)
class TargetTextWithSourceAudioDataset(MapStyleABC):
    text: MapStyleABC
    source_audio: MapStyleABC

    def __post_init__(self) -> None:
        _require_same_sample_count(
            self.text,
            self.source_audio,
            context="target TTS reference source",
        )

    def __len__(self) -> int:
        return len(self.text)

    def __getitem__(self, index: int) -> Sample:
        text = self.text[index]
        audio = self.source_audio[index]
        return {
            (Role.TARGET, Modality.TEXT): text[Role.TARGET, Modality.TEXT],
            (Role.SOURCE, Modality.AUDIO): audio[Role.SOURCE, Modality.AUDIO],
        }


@dataclass(frozen=True)
class PreparedTTSDataset(MapStyleABC):
    text: MapStyleABC
    source_audio: MapStyleABC
    target_audio: MapStyleABC

    def __post_init__(self) -> None:
        _require_same_sample_count(
            self.text,
            self.source_audio,
            self.target_audio,
            context="prepared TTS store assembly",
        )

    def __len__(self) -> int:
        return len(self.text)

    def __getitem__(self, index: int) -> Sample:
        text = self.text[index]
        source_audio = self.source_audio[index]
        target_audio = self.target_audio[index]
        return {
            (Role.SOURCE, Modality.TEXT): text[Role.SOURCE, Modality.TEXT],
            (Role.TARGET, Modality.TEXT): text[Role.TARGET, Modality.TEXT],
            (Role.SOURCE, Modality.AUDIO): source_audio[Role.SOURCE, Modality.AUDIO],
            (Role.TARGET, Modality.AUDIO): target_audio[Role.TARGET, Modality.AUDIO],
        }


@dataclass(frozen=True)
class RoleTextDataset:
    dataset: MapStyleABC
    role: Role
    reference_seconds: float | None = None

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Sample:
        return role_text_sample(
            self.dataset[index],
            self.role,
            reference_seconds=self.reference_seconds,
        )

    def __iter__(self) -> Iterable[Sample]:
        for index in range(len(self)):
            yield self[index]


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
    dataset = cast(Any, Preset.WMT19).create(
        split=split,
        source_lang=source_lang,
        target_lang=target_lang,
        streaming=True,
    )
    yield from islice(dataset, offset, offset + limit)


def role_text_dataset(
    dataset: Iterable[Sample],
    role: Role,
    *,
    reference_seconds: float | None = None,
) -> Iterable[Sample]:
    for sample in dataset:
        yield role_text_sample(sample, role, reference_seconds=reference_seconds)


def role_text_sample(
    sample: Sample,
    role: Role,
    *,
    reference_seconds: float | None = None,
) -> Sample:
    output: dict[tuple[Role, Modality], Any] = {
        (role, Modality.TEXT): sample[role, Modality.TEXT],
    }
    if role is Role.TARGET:
        source_audio = cast(AudioItem, sample[Role.SOURCE, Modality.AUDIO])
        output[Role.SOURCE, Modality.AUDIO] = reference_audio(
            source_audio,
            reference_seconds,
        )
    return cast(Sample, output)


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


def target_audio_store_name(reference_seconds: float | None) -> str:
    if reference_seconds is None:
        return "target-audio"
    return f"target-audio-ref{reference_seconds:g}s"


def store_dataset(path: Path, split: str) -> AnyDataset:
    return AnyDataset(Spec(source=Source.STORE, path=str(path), split=split))


def _require_same_sample_count(
    first: MapStyleABC,
    *rest: MapStyleABC,
    context: str,
) -> None:
    expected = len(first)
    for dataset in rest:
        actual = len(dataset)
        if actual != expected:
            raise ValueError(
                f"{context} requires equal sample counts; got {expected} and {actual}."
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
        tts_reference_seconds=args.tts_reference_seconds,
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
