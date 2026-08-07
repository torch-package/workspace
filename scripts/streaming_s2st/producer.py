"""Resume WMT19 bidirectional S2ST synthesis and publish trainable snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from anydataset.types import Sample, TextItem
from speech_to_speech.datamodule.streaming import (
    StreamStatus,
    WorkspaceSnapshotLoader,
)
from speech_to_speech.synthesis import (
    Components,
    PipelineConfig,
    SnapshotPublisher,
    StagePlacement,
    StreamingSynthesisPipeline,
    SynthesisStageCache,
    SynthesisTelemetry,
)

from scripts.streaming_s2st.models import (
    LongCatCodec,
    QwenSourceTTS,
    QwenTranslation,
)
from scripts.streaming_s2st.moss_process import (
    MOSS_RUNTIME_PROFILE,
    MossTargetTTSProcess,
)
from zhuyin.datasets.wmt19 import translation_seed, wmt19
from zhuyin.env import context

DEFAULT_SOURCE_TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
DEFAULT_SOURCE_TTS_REVISION = "0c0e3051f131929182e2c023b9537f8b1c68adfe"
DEFAULT_TRANSLATION_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_TRANSLATION_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DEFAULT_TARGET_TTS_MODEL = "OpenMOSS-Team/MOSS-TTS-v1.5"
DEFAULT_TARGET_TTS_REVISION = "cdd3b911b1585e3f2dbc7775ef10f9926f58850a"
DEFAULT_TARGET_CODEC_MODEL = "OpenMOSS-Team/MOSS-Audio-Tokenizer"
DEFAULT_TARGET_CODEC_REVISION = "3cd226ba2947efa357ef453bcad111b6eafba782"
DEFAULT_LONGCAT_REVISION = "5c2493c6c68959bd9ad4b06cc3df9292fc1d670f"


@dataclass(frozen=True)
class ProducerConfig:
    root: Path
    stream_id: str
    expected_samples: int
    codec: str
    split: str
    filter: wmt19.Filter
    pair_offset: int
    pair_limit: int | None
    batch_size: int
    source_tts_model: str
    source_tts_revision: str
    translation_model: str
    translation_revision: str
    target_tts_model: str
    target_tts_revision: str
    target_tts_python: Path | None
    target_codec_model: str
    target_codec_revision: str
    source_zh_speaker: str
    source_en_speaker: str
    source_tts_device: str
    translation_device: str
    target_tts_device: str
    codec_device: str
    dtype: str
    attn_implementation: str | None
    translation_max_new_tokens: int
    target_tts_max_new_tokens: int
    target_reference_seconds: float
    longcat_cache_dir: Path | None
    longcat_revision: str
    gpu_sample_interval_seconds: float


class SelectedSeeds:
    """Contiguous logical slice that preserves the diagnostic reference API."""

    def __init__(
        self,
        dataset: translation_seed.TranslationSeedDataset,
        *,
        pair_offset: int,
        pair_limit: int | None,
    ) -> None:
        if len(dataset) % 2:
            raise ValueError("bidirectional translation seed count must be even.")
        if type(pair_offset) is not int or pair_offset < 0:
            raise ValueError("translation seed pair_offset must be non-negative.")
        if pair_limit is not None and (
            type(pair_limit) is not int or pair_limit <= 0
        ):
            raise ValueError("translation seed pair_limit must be positive when set.")
        self.dataset = dataset
        self.offset = 2 * pair_offset
        available_pairs = max(0, len(dataset) // 2 - pair_offset)
        pair_count = (
            available_pairs
            if pair_limit is None
            else min(pair_limit, available_pairs)
        )
        self.count = 2 * pair_count
        if self.count <= 0:
            raise ValueError("selected translation seed dataset must not be empty.")

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Sample:
        return self.dataset[self.offset + _index(index, len(self))]

    def reference_translation(self, index: int) -> TextItem:
        return self.dataset.reference_translation(
            self.offset + _index(index, len(self))
        )


def run(
    config: ProducerConfig,
    *,
    dataset: SelectedSeeds | None = None,
    components: Components | None = None,
) -> StreamStatus:
    """Run or resume one stream using injected components for lightweight tests."""

    _validate_config(
        config,
        require_target_tts_python=components is None,
    )
    if config.codec != "longcat":
        raise ValueError("the WMT19 streaming producer currently supports codec=longcat.")
    identity_sha256 = _ensure_identity(config)
    publisher = SnapshotPublisher(
        config.root,
        stream_id=config.stream_id,
        expected_samples=config.expected_samples,
        codec=config.codec,
        split=config.split,
        loader=WorkspaceSnapshotLoader(codec=config.codec, split=config.split),
    )
    placements = _placements(config)
    with SynthesisTelemetry(
        config.root,
        gpu_sample_interval_seconds=config.gpu_sample_interval_seconds,
    ) as telemetry:
        telemetry.event(
            "producer_config",
            producer_identity_sha256=identity_sha256,
            **_event_config(config, placements),
        )
        status = publisher.feed.status()
        if status.seal is not None:
            telemetry.event(
                "pipeline_already_sealed",
                sample_count=status.catalog.sample_count,
                snapshot_count=len(status.catalog.snapshots),
            )
            return status
        seeds = dataset or SelectedSeeds(
            translation_seed.load(split=config.split, filter=config.filter),
            pair_offset=config.pair_offset,
            pair_limit=config.pair_limit,
        )
        if len(seeds) != config.expected_samples:
            raise ValueError(
                "selected bidirectional WMT19 seed count does not match "
                f"S2S_SYNTHESIS_EXPECTED_SAMPLES: {len(seeds)} != "
                f"{config.expected_samples}."
            )
        owned_target_tts: MossTargetTTSProcess | None = None
        if components is None:
            loaded = _load_components(config, placements, telemetry)
            owned_target_tts = cast(MossTargetTTSProcess, loaded.target_tts)
        else:
            loaded = components
        try:
            return StreamingSynthesisPipeline(
                seeds,
                loaded,
                publisher,
                PipelineConfig(
                    batch_size=config.batch_size,
                    source_tts=placements["source_tts"],
                    translation=placements["translation"],
                    target_tts=placements["target_tts"],
                    codec=placements["codec"],
                ),
                cache=SynthesisStageCache(
                    config.root,
                    stream_id=config.stream_id,
                    split=config.split,
                    identity_sha256=identity_sha256,
                ),
            ).run(telemetry)
        finally:
            if owned_target_tts is not None:
                owned_target_tts.close()


def _load_components(
    config: ProducerConfig,
    placements: Mapping[str, StagePlacement],
    telemetry: SynthesisTelemetry,
) -> Components:
    target_tts_python = _validated_target_tts_python(config, required=True)
    if target_tts_python is None:
        raise AssertionError("required target TTS Python was not resolved.")
    with telemetry.stage(
        "source_tts_load",
        device=config.source_tts_device,
        gpu_ids=placements["source_tts"].gpu_ids,
    ):
        source_tts = QwenSourceTTS(
            model=config.source_tts_model,
            revision=config.source_tts_revision,
            device=config.source_tts_device,
            zh_speaker=config.source_zh_speaker,
            en_speaker=config.source_en_speaker,
            dtype=config.dtype,
            attn_implementation=config.attn_implementation,
        )
    with telemetry.stage(
        "translation_load",
        device=config.translation_device,
        gpu_ids=placements["translation"].gpu_ids,
    ):
        translation = QwenTranslation(
            model=config.translation_model,
            revision=config.translation_revision,
            device=config.translation_device,
            dtype=config.dtype,
            attn_implementation=config.attn_implementation,
            max_new_tokens=config.translation_max_new_tokens,
        )
    target_tts: MossTargetTTSProcess | None = None
    try:
        with telemetry.stage(
            "target_tts_load",
            device=config.target_tts_device,
            gpu_ids=placements["target_tts"].gpu_ids,
        ):
            target_tts = MossTargetTTSProcess(
                python_executable=target_tts_python,
                model=config.target_tts_model,
                revision=config.target_tts_revision,
                codec_model=config.target_codec_model,
                codec_revision=config.target_codec_revision,
                device=config.target_tts_device,
                dtype=config.dtype,
                attn_implementation=config.attn_implementation,
                max_new_tokens=config.target_tts_max_new_tokens,
                reference_seconds=config.target_reference_seconds,
            )
        telemetry.event(
            "target_tts_worker_ready",
            worker_pid=target_tts.pid,
            python_executable=target_tts.python_executable,
            runtime_profile=target_tts.runtime_profile,
            runtime_details=dict(target_tts.runtime_details),
        )
        with telemetry.stage(
            "codec_load",
            device=config.codec_device,
            gpu_ids=placements["codec"].gpu_ids,
        ):
            codec = LongCatCodec(
                device=config.codec_device,
                cache_dir=config.longcat_cache_dir,
                revision=config.longcat_revision,
            )
    except BaseException:
        if target_tts is not None:
            target_tts.close()
        raise
    if target_tts is None:
        raise AssertionError("target TTS worker was not loaded.")
    return Components(
        source_tts=source_tts,
        translation=translation,
        target_tts=target_tts,
        codec=codec,
    )


def config_from_args(
    args: argparse.Namespace,
    environment: Mapping[str, str],
) -> ProducerConfig:
    input_codec = environment.get(
        "S2S_SYNTHESIS_INPUT_CODEC",
        _required(environment, "S2S_SYNTHESIS_CODEC"),
    )
    codec = _required(environment, "S2S_SYNTHESIS_CODEC")
    if input_codec != codec:
        raise ValueError("the WMT19 producer requires identical input/output codecs.")
    return ProducerConfig(
        root=Path(_required(environment, "S2S_SYNTHESIS_ROOT")).expanduser().resolve(),
        stream_id=_required(environment, "S2S_SYNTHESIS_STREAM_ID"),
        expected_samples=_positive_int(
            _required(environment, "S2S_SYNTHESIS_EXPECTED_SAMPLES"),
            "S2S_SYNTHESIS_EXPECTED_SAMPLES",
        ),
        codec=codec,
        split=_required(environment, "S2S_SYNTHESIS_SPLIT"),
        filter=wmt19.Filter(args.filter),
        pair_offset=args.pair_offset,
        pair_limit=args.pair_limit,
        batch_size=args.batch_size,
        source_tts_model=args.source_tts_model,
        source_tts_revision=args.source_tts_revision,
        translation_model=args.translation_model,
        translation_revision=args.translation_revision,
        target_tts_model=args.target_tts_model,
        target_tts_revision=args.target_tts_revision,
        target_tts_python=(
            None
            if args.target_tts_python is None
            else _absolute_path(args.target_tts_python)
        ),
        target_codec_model=args.target_codec_model,
        target_codec_revision=args.target_codec_revision,
        source_zh_speaker=args.source_zh_speaker,
        source_en_speaker=args.source_en_speaker,
        source_tts_device=args.source_tts_device,
        translation_device=args.translation_device,
        target_tts_device=args.target_tts_device,
        codec_device=args.codec_device,
        dtype=args.dtype,
        attn_implementation=(
            None if args.attn_implementation == "none" else args.attn_implementation
        ),
        translation_max_new_tokens=args.translation_max_new_tokens,
        target_tts_max_new_tokens=args.target_tts_max_new_tokens,
        target_reference_seconds=args.target_reference_seconds,
        longcat_cache_dir=args.longcat_cache_dir,
        longcat_revision=args.longcat_revision,
        gpu_sample_interval_seconds=args.gpu_sample_interval_seconds,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--filter",
        choices=tuple(value.value for value in wmt19.Filter),
        default=wmt19.Filter.DEFAULT.value,
    )
    parser.add_argument("--pair-offset", type=int, default=0)
    parser.add_argument("--pair-limit", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--source-tts-model", default=DEFAULT_SOURCE_TTS_MODEL)
    parser.add_argument("--source-tts-revision", default=DEFAULT_SOURCE_TTS_REVISION)
    parser.add_argument("--translation-model", default=DEFAULT_TRANSLATION_MODEL)
    parser.add_argument("--translation-revision", default=DEFAULT_TRANSLATION_REVISION)
    parser.add_argument("--target-tts-model", default=DEFAULT_TARGET_TTS_MODEL)
    parser.add_argument("--target-tts-revision", default=DEFAULT_TARGET_TTS_REVISION)
    parser.add_argument("--target-tts-python", type=Path)
    parser.add_argument("--target-codec-model", default=DEFAULT_TARGET_CODEC_MODEL)
    parser.add_argument("--target-codec-revision", default=DEFAULT_TARGET_CODEC_REVISION)
    parser.add_argument("--source-zh-speaker", default="vivian")
    parser.add_argument("--source-en-speaker", default="ryan")
    parser.add_argument("--source-tts-device", default="cuda:0")
    parser.add_argument("--translation-device", default="cuda:1")
    parser.add_argument("--target-tts-device", default="cuda:2")
    parser.add_argument("--codec-device", default="cuda:3")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    parser.add_argument("--translation-max-new-tokens", type=int, default=96)
    parser.add_argument("--target-tts-max-new-tokens", type=int, default=128)
    parser.add_argument("--target-reference-seconds", type=float, default=8.0)
    parser.add_argument("--longcat-cache-dir", type=Path)
    parser.add_argument("--longcat-revision", default=DEFAULT_LONGCAT_REVISION)
    parser.add_argument("--gpu-sample-interval-seconds", type=float, default=1.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = config_from_args(args, os.environ)
    with context():
        status = run(config)
    print(
        json.dumps(
            {
                "stream_id": config.stream_id,
                "sample_count": status.catalog.sample_count,
                "snapshot_count": len(status.catalog.snapshots),
                "sealed": status.seal is not None,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


def _validate_config(
    config: ProducerConfig,
    *,
    require_target_tts_python: bool = False,
) -> None:
    if config.expected_samples % 2:
        raise ValueError("producer expected_samples must be an even 2N seed count.")
    if config.pair_offset < 0:
        raise ValueError("producer pair_offset must be non-negative.")
    if config.pair_limit is not None and config.pair_limit <= 0:
        raise ValueError("producer pair_limit must be positive when set.")
    if config.batch_size <= 0:
        raise ValueError("producer batch_size must be positive.")
    if config.translation_max_new_tokens <= 0:
        raise ValueError("translation max_new_tokens must be positive.")
    if config.target_tts_max_new_tokens <= 0:
        raise ValueError("target TTS max_new_tokens must be positive.")
    _validated_target_tts_python(
        config,
        required=require_target_tts_python,
    )
    if (
        not math.isfinite(config.target_reference_seconds)
        or config.target_reference_seconds <= 0
    ):
        raise ValueError("target reference seconds must be finite and positive.")
    if (
        not math.isfinite(config.gpu_sample_interval_seconds)
        or config.gpu_sample_interval_seconds < 0
    ):
        raise ValueError("GPU sample interval must be finite and non-negative.")


def _placements(config: ProducerConfig) -> dict[str, StagePlacement]:
    return {
        name: StagePlacement(device=device, gpu_ids=_physical_gpu_ids(device))
        for name, device in (
            ("source_tts", config.source_tts_device),
            ("translation", config.translation_device),
            ("target_tts", config.target_tts_device),
            ("codec", config.codec_device),
        )
    }


def _physical_gpu_ids(device: str) -> tuple[int | str, ...]:
    resolved = torch.device(device)
    if resolved.type != "cuda":
        return ()
    logical = 0 if resolved.index is None else resolved.index
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or not visible.strip():
        return (logical,)
    values = tuple(value.strip() for value in visible.split(",") if value.strip())
    if logical >= len(values):
        raise ValueError(
            f"device {device!r} is outside CUDA_VISIBLE_DEVICES={visible!r}."
        )
    physical = values[logical]
    return (int(physical) if physical.isdecimal() else physical,)


def _event_config(
    config: ProducerConfig,
    placements: Mapping[str, StagePlacement],
) -> dict[str, object]:
    return {
        **_producer_config(config),
        "target_tts_python_executable": (
            None
            if config.target_tts_python is None
            else str(_absolute_path(config.target_tts_python))
        ),
        "placements": {
            name: {
                "device": placement.device,
                "gpu_ids": list(placement.gpu_ids),
            }
            for name, placement in placements.items()
        },
    }


def _producer_config(config: ProducerConfig) -> dict[str, object]:
    return {
        "stream_id": config.stream_id,
        "expected_samples": config.expected_samples,
        "codec": config.codec,
        "split": config.split,
        "filter": config.filter.value,
        "pair_offset": config.pair_offset,
        "pair_limit": config.pair_limit,
        "batch_size": config.batch_size,
        "dtype": config.dtype,
        "attn_implementation": config.attn_implementation,
        "models": {
            "source_tts": {
                "model": config.source_tts_model,
                "revision": config.source_tts_revision,
            },
            "translation": {
                "model": config.translation_model,
                "revision": config.translation_revision,
                "max_new_tokens": config.translation_max_new_tokens,
            },
            "target_tts": {
                "model": config.target_tts_model,
                "revision": config.target_tts_revision,
                "runtime_profile": MOSS_RUNTIME_PROFILE,
                "max_new_tokens": config.target_tts_max_new_tokens,
                "reference_seconds": config.target_reference_seconds,
            },
            "target_codec": {
                "model": config.target_codec_model,
                "revision": config.target_codec_revision,
            },
            "codec": {
                "name": "longcat",
                "revision": config.longcat_revision,
            },
        },
        "source_speakers": {
            "zh": config.source_zh_speaker,
            "en": config.source_en_speaker,
        },
    }


def _ensure_identity(config: ProducerConfig) -> str:
    payload = {
        "schema": "workspace-streaming-s2st-producer-v2",
        **_producer_config(config),
    }
    data = (
        json.dumps(
            payload,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    config.root.mkdir(parents=True, exist_ok=True)
    path = config.root / "producer_identity.json"
    lock_path = config.root / ".producer-identity.lock"
    with lock_path.open("a", encoding="utf-8") as lock:
        import fcntl

        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if path.exists():
            existing = path.read_bytes()
            if existing != data:
                raise ValueError(
                    "streaming producer configuration does not match "
                    f"the existing stream identity: {path}."
                )
            return digest
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_bytes(data)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return digest


def _validated_target_tts_python(
    config: ProducerConfig,
    *,
    required: bool,
) -> Path | None:
    path = config.target_tts_python
    if path is None:
        if required:
            raise ValueError(
                "--target-tts-python is required when producer components are loaded."
            )
        return None
    absolute = _absolute_path(path)
    if not absolute.is_file():
        raise ValueError(f"target TTS Python executable is not a file: {absolute}.")
    if not os.access(absolute, os.X_OK):
        raise ValueError(f"target TTS Python executable is not executable: {absolute}.")
    return absolute


def _absolute_path(path: Path) -> Path:
    return Path(os.path.abspath(path.expanduser()))


def _required(environment: Mapping[str, str], name: str) -> str:
    value = environment.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _positive_int(value: str, name: str) -> int:
    try:
        result = int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return result


def _index(index: int, length: int) -> int:
    if type(index) is not int:
        raise TypeError("selected translation seed index must be an integer.")
    resolved = index + length if index < 0 else index
    if resolved < 0 or resolved >= length:
        raise IndexError("selected translation seed index out of range.")
    return resolved


if __name__ == "__main__":
    main()
