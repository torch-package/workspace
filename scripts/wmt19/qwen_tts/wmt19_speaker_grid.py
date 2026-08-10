"""Materialize WMT19 source/target texts with Qwen TTS speaker-grid expansion.

The script expands each native WMT19 sample into a flat set of Qwen TTS tasks:
one task per selected text role and speaker id. For the default source/target
roles and two speakers, 10,000 WMT19 samples become 40,000 generated audio rows.

The output store is intentionally flat for robust parallel materialization and
resume. Production defaults encode Ogg/Opus file payloads and expand 10,000
WMT19 samples into 40,000 source/target-by-speaker rows. A side manifest records
the source sample, role, and speaker for every flat row so downstream tokenizer
preparation can regroup rows by source_index.
"""

from __future__ import annotations

import argparse
import errno
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, cast

from anydataset.dataset import MapStyleABC
from anydataset.store import ModalityMaterializer
from anydataset.types import Lang, Modality, Role, Sample, TextItem, TextMeta, TextReq, TextView

from scripts.wmt19.qwen_tts.speech import QWEN_AUDIO_FORMATS, QwenProviderFactory
from scripts.wmt19_tts.io import (
    Stage,
    is_ready_store,
    ready_stage,
    store_sample_count,
    write_json,
)
from scripts.wmt19_tts.io import stage as new_stage
from zhuyin.datasets.wmt19 import wmt19
from zhuyin.datasets.wmt19.qwen_tts import (
    speaker_grid_manifest_path,
    speaker_grid_root,
    speaker_grid_summary_manifest_path,
    speaker_grid_variant,
)
from zhuyin.env import context

DEFAULT_SPEAKERS = ("vivian", "ryan")
DEFAULT_ROLES = (Role.SOURCE, Role.TARGET)
DEFAULT_LIMIT = 10_000
DEFAULT_BATCH_SIZE = 32
DEFAULT_NUM_WORKERS = 4
DEFAULT_PREFETCH_FACTOR = 2
DEFAULT_WRITE_WORKERS = 2
DEFAULT_WRITE_PREFETCH = 4
DEFAULT_COMMIT_SAMPLES = 64
DEFAULT_AUDIO_FORMAT = "opus"
DEFAULT_SOURCE_FILTER = wmt19.Filter.DEFAULT


@dataclass(frozen=True)
class SpeakerGridConfig:
    """Resolved speaker-grid materialization options."""

    output_dir: Path
    reports_dir: Path
    manifest_path: Path
    manifest_jsonl_path: Path
    split: str
    source_filter: wmt19.Filter | None
    offset: int
    limit: int
    roles: tuple[Role, ...]
    speaker_ids: tuple[str, ...]
    model: str | None
    language: str
    audio_format: str
    opus_compression_level: float
    batch_size: int
    num_workers: int
    prefetch_factor: int | None
    write_workers: int
    write_prefetch: int | None
    max_shard_samples: int
    commit_samples: int
    devices: str
    explicit_devices: tuple[str, ...]
    device_map: str | None
    dtype: str | None
    attn_implementation: str | None
    top_k: int | None
    top_p: float | None
    temperature: float | None

    @property
    def selected_devices(self) -> str | tuple[str, ...]:
        """Return the concrete materializer device selector."""

        return self.explicit_devices or self.devices


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        config = config_from_args(args)

        started_at = time.perf_counter()
        stage = write_speaker_grid_store(config)
        summary = {
            "config": run_config(config),
            "stage": stage,
            "seconds": time.perf_counter() - started_at,
        }
        config.reports_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            config.reports_dir / "prepare_wmt19/qwen_tts/speaker_grid/waveform_summary.json",
            summary,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def write_speaker_grid_store(config: SpeakerGridConfig) -> Stage:
    if is_ready_store(config.output_dir):
        write_manifest(config)
        return ready_stage("qwen_tts_speaker_grid", config.output_dir)

    start = time.perf_counter()
    try:
        ModalityMaterializer(
            config.output_dir,
            split=config.split,
            max_shard_samples=config.max_shard_samples,
            fragment_samples=config.commit_samples,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            prefetch_factor=config.prefetch_factor,
            write_workers=config.write_workers,
            write_prefetch=config.write_prefetch,
            keep_schema={
                (Role.DEFAULT, Modality.TEXT): TextReq(
                    views=frozenset({TextView.TEXT, TextView.SPEAKERS}),
                    meta=frozenset({TextMeta.SOURCE_INDEX, TextMeta.LANG}),
                )
            },
            input_id=(
                f"wmt19-qwen-speaker-grid-{config.split}-"
                f"{_filter_name(config.source_filter) or 'raw'}-"
                f"{config.offset}-{config.limit}-"
                f"{','.join(role.value for role in config.roles)}-"
                f"{','.join(config.speaker_ids)}"
            ),
            provider_id=f"qwen-tts-speaker-grid-{config.audio_format}",
        ).write(
            dataset_factory=SpeakerGridDatasetFactory(
                split=config.split,
                source_filter=config.source_filter,
                offset=config.offset,
                limit=config.limit,
                roles=config.roles,
                speaker_ids=config.speaker_ids,
            ),
            provider_factory=QwenProviderFactory(
                model=config.model,
                default_language=config.language,
                runtime_kwargs=runtime_kwargs(config),
                load_options=load_options(config),
                audio_format=config.audio_format,
                opus_compression_level=config.opus_compression_level,
            ),
            devices=config.selected_devices,
        )
    except OSError as exc:
        if exc.errno == errno.ENOTEMPTY and is_ready_store(config.output_dir):
            write_manifest(config)
            return ready_stage("qwen_tts_speaker_grid", config.output_dir)
        raise
    write_manifest(config)
    return new_stage(
        "qwen_tts_speaker_grid",
        config.output_dir,
        seconds=time.perf_counter() - start,
        sample_count=store_sample_count(config.output_dir),
    )


@dataclass(frozen=True)
class SpeakerGridDatasetFactory:
    split: str
    source_filter: wmt19.Filter | None
    offset: int
    limit: int
    roles: tuple[Role, ...]
    speaker_ids: tuple[str, ...]

    def __call__(self) -> SpeakerGridDataset:
        return SpeakerGridDataset(
            WMT19TextFactory(self.split, self.source_filter)(),
            offset=self.offset,
            limit=self.limit,
            roles=self.roles,
            speaker_ids=self.speaker_ids,
        )


@dataclass(frozen=True)
class WMT19TextFactory:
    """Picklable native WMT19 text source for one published filter policy."""

    split: str
    source_filter: wmt19.Filter | None

    def __call__(self) -> MapStyleABC:
        if self.source_filter is None:
            return wmt19.raw(split=self.split)
        return wmt19.load(split=self.split, filter=self.source_filter)


class SpeakerGridDataset:
    """Flat WMT19 speaker-grid task view for Qwen TTS materialization."""

    def __init__(
        self,
        dataset: MapStyleABC,
        *,
        offset: int,
        limit: int,
        roles: tuple[Role, ...],
        speaker_ids: tuple[str, ...],
    ) -> None:
        self.dataset = dataset
        self.offset = _non_negative_int(offset, name="offset")
        self.limit = _positive_int(limit, name="limit")
        self.roles = _roles(roles)
        self.speaker_ids = _speaker_ids(speaker_ids)
        available = max(0, len(dataset) - self.offset)
        self.source_count = min(self.limit, available)

    def __len__(self) -> int:
        return self.source_count * len(self.roles) * len(self.speaker_ids)

    def __getitem__(self, index: int) -> Sample:
        task = speaker_grid_task(
            index,
            roles=self.roles,
            speaker_ids=self.speaker_ids,
        )
        dataset_index = self.offset + task.source_index
        source_sample = self.dataset[dataset_index]
        source_index = _global_index(self.dataset, dataset_index)
        text = _text_item(source_sample[task.role, Modality.TEXT], task.role)
        meta = dict(text.meta)
        meta[TextMeta.SOURCE_INDEX] = source_index
        meta[TextMeta.LANG] = _role_lang(task.role)
        return {
            (Role.DEFAULT, Modality.TEXT): TextItem(
                views={
                    TextView.TEXT: text.views[TextView.TEXT],
                    TextView.SPEAKERS: task.speaker_id,
                },
                meta=meta,
            )
        }


@dataclass(frozen=True)
class SpeakerGridTask:
    source_index: int
    role: Role
    speaker_id: str


def speaker_grid_task(
    flat_index: int,
    *,
    roles: tuple[Role, ...],
    speaker_ids: tuple[str, ...],
) -> SpeakerGridTask:
    if flat_index < 0:
        raise IndexError("flat_index must be non-negative.")
    task_count = len(roles) * len(speaker_ids)
    source_index, task_index = divmod(flat_index, task_count)
    role_index, speaker_index = divmod(task_index, len(speaker_ids))
    return SpeakerGridTask(
        source_index=source_index,
        role=roles[role_index],
        speaker_id=speaker_ids[speaker_index],
    )


def write_manifest(config: SpeakerGridConfig) -> None:
    source_indices = speaker_grid_source_indices(config)
    source_count = len(source_indices)
    entries = []
    total = source_count * len(config.roles) * len(config.speaker_ids)
    roles = config.roles
    speakers = config.speaker_ids
    for flat_index in range(total):
        task = speaker_grid_task(flat_index, roles=roles, speaker_ids=speakers)
        entries.append(
            {
                "flat_index": flat_index,
                "source_index": source_indices[task.source_index],
                "role": task.role.value,
                "speaker_id": task.speaker_id,
            }
        )
    manifest = {
        "dataset": "wmt19",
        "source_dataset": "wmt19",
        "source_filter": _filter_name(config.source_filter),
        "split": config.split,
        "offset": config.offset,
        "limit": config.limit,
        "source_count": source_count,
        "roles": [role.value for role in config.roles],
        "speaker_ids": list(config.speaker_ids),
        "audio_format": config.audio_format,
        "output_dir": str(config.output_dir),
        "flat_sample_count": total,
        "entries": entries,
    }
    config.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    config.manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with config.manifest_jsonl_path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")


def speaker_grid_source_count(config: SpeakerGridConfig) -> int:
    return len(speaker_grid_source_indices(config))


def speaker_grid_source_indices(config: SpeakerGridConfig) -> tuple[int, ...]:
    dataset = WMT19TextFactory(config.split, config.source_filter)()
    available = max(0, len(dataset) - config.offset)
    count = min(config.limit, available)
    return tuple(
        _global_index(dataset, config.offset + index)
        for index in range(count)
    )


def _global_index(dataset: MapStyleABC, index: int) -> int:
    method = getattr(dataset, "global_index", None)
    value = index if not callable(method) else cast(Callable[[int], int], method)(index)
    if type(value) is not int:
        raise TypeError("dataset global_index() must return an integer.")
    if value < 0:
        raise ValueError("dataset global_index() must return a non-negative integer.")
    return value


def config_from_args(args: argparse.Namespace) -> SpeakerGridConfig:
    output_dir = speaker_grid_root(
        args.output_dir,
        variant=speaker_grid_variant(
            split=args.split,
            offset=args.offset,
            limit=args.limit,
        ),
    )
    return SpeakerGridConfig(
        output_dir=output_dir,
        reports_dir=output_dir / "reports",
        manifest_path=speaker_grid_summary_manifest_path(output_dir),
        manifest_jsonl_path=speaker_grid_manifest_path(output_dir),
        split=args.split,
        source_filter=args.source_filter,
        offset=args.offset,
        limit=args.limit,
        roles=tuple(args.roles),
        speaker_ids=tuple(args.speaker_id),
        model=args.model,
        language=args.language,
        audio_format=args.audio_format,
        opus_compression_level=args.opus_compression_level,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
        max_shard_samples=args.max_shard_samples,
        commit_samples=args.commit_samples,
        devices=args.devices,
        explicit_devices=tuple(args.device) if args.device else (),
        device_map=args.device_map,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
    )


def run_config(config: SpeakerGridConfig) -> dict[str, Any]:
    return {
        "output_dir": str(config.output_dir),
        "manifest_path": str(config.manifest_path),
        "split": config.split,
        "source_filter": _filter_name(config.source_filter),
        "offset": config.offset,
        "limit": config.limit,
        "roles": [role.value for role in config.roles],
        "speaker_ids": list(config.speaker_ids),
        "devices": config.selected_devices,
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "prefetch_factor": config.prefetch_factor,
        "write_workers": config.write_workers,
        "write_prefetch": config.write_prefetch,
        "commit_samples": config.commit_samples,
        "audio_format": config.audio_format,
        "opus_compression_level": config.opus_compression_level,
        "model": config.model,
        "language": config.language,
    }


def load_options(config: SpeakerGridConfig) -> dict[str, object]:
    options: dict[str, object] = {}
    if config.device_map is not None:
        options["device_map"] = config.device_map
    if config.dtype is not None:
        options["dtype"] = _torch_dtype(config.dtype)
    if config.attn_implementation is not None:
        options["attn_implementation"] = config.attn_implementation
    return options


def runtime_kwargs(config: SpeakerGridConfig) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if config.top_k is not None:
        kwargs["top_k"] = config.top_k
    if config.top_p is not None:
        kwargs["top_p"] = config.top_p
    if config.temperature is not None:
        kwargs["temperature"] = config.temperature
    return kwargs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--split", default="train")
    source_filter = parser.add_mutually_exclusive_group()
    source_filter.add_argument(
        "--source-filter",
        type=wmt19.Filter,
        choices=tuple(wmt19.Filter),
    )
    source_filter.add_argument(
        "--raw-source",
        dest="source_filter",
        action="store_const",
        const=None,
        help="Read the complete native WMT19 source instead of a published filter policy.",
    )
    parser.add_argument("--offset", type=_non_negative_int_arg, default=0)
    parser.add_argument("--limit", type=_positive_int_arg, default=DEFAULT_LIMIT)
    parser.add_argument("--role", action="append", type=_role, default=None)
    parser.add_argument("--speaker-id", action="append", type=_non_empty_str, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--language", default="Auto")
    parser.add_argument("--audio-format", choices=QWEN_AUDIO_FORMATS, default=DEFAULT_AUDIO_FORMAT)
    parser.add_argument(
        "--opus-compression-level",
        type=_unit_interval_arg,
        default=0.8,
    )
    parser.add_argument("--batch-size", type=_positive_int_arg, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--num-workers",
        type=_non_negative_int_arg,
        default=DEFAULT_NUM_WORKERS,
    )
    parser.add_argument(
        "--prefetch-factor",
        type=_positive_int_arg,
        default=DEFAULT_PREFETCH_FACTOR,
    )
    parser.add_argument(
        "--write-workers",
        type=_non_negative_int_arg,
        default=DEFAULT_WRITE_WORKERS,
    )
    parser.add_argument(
        "--write-prefetch",
        type=_positive_int_arg,
        default=DEFAULT_WRITE_PREFETCH,
    )
    parser.add_argument("--max-shard-samples", type=_positive_int_arg, default=100_000)
    parser.add_argument(
        "--commit-samples",
        type=_positive_int_arg,
        default=DEFAULT_COMMIT_SAMPLES,
    )
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--device", action="append", type=_non_empty_str, default=None)
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.set_defaults(source_filter=DEFAULT_SOURCE_FILTER)
    args = parser.parse_args(argv)
    if args.role is None:
        args.roles = DEFAULT_ROLES
    else:
        args.roles = tuple(args.role)
    if args.speaker_id is None:
        args.speaker_id = list(DEFAULT_SPEAKERS)
    if args.num_workers == 0:
        args.prefetch_factor = None
    if args.write_workers == 0:
        args.write_prefetch = None
    return args


def _role(value: str) -> Role:
    try:
        role = Role(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("role must be one of: source, target, default") from exc
    if role is Role.DEFAULT:
        raise argparse.ArgumentTypeError("default role is reserved for generated flat tasks.")
    return role


def _filter_name(value: wmt19.Filter | None) -> str | None:
    return None if value is None else value.value


def _roles(values: tuple[Role, ...]) -> tuple[Role, ...]:
    if not values:
        raise ValueError("at least one role is required.")
    if len(set(values)) != len(values):
        raise ValueError("roles must be unique.")
    return values


def _speaker_ids(values: tuple[str, ...]) -> tuple[str, ...]:
    if not values:
        raise ValueError("at least one speaker id is required.")
    if len(set(values)) != len(values):
        raise ValueError("speaker ids must be unique.")
    for value in values:
        _non_empty_str(value)
    return values


def _text_item(value: object, role: Role) -> TextItem:
    if not isinstance(value, TextItem):
        raise TypeError(f"{role.value} text entry must be a TextItem.")
    if TextView.TEXT not in value.views:
        raise ValueError(f"{role.value} text entry is missing TextView.TEXT.")
    return value


def _role_lang(role: Role) -> Lang:
    if role is Role.SOURCE:
        return Lang.ZH
    if role is Role.TARGET:
        return Lang.EN
    raise ValueError(f"speaker-grid role {role.value!r} does not have a language.")


def _torch_dtype(value: str) -> object:
    import torch

    dtype = getattr(torch, value, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unknown torch dtype: {value!r}")
    return dtype


def _positive_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _non_negative_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be non-negative.")
    return value


def _positive_int_arg(value: str) -> int:
    try:
        return _positive_int(int(value), name="value")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _non_negative_int_arg(value: str) -> int:
    try:
        return _non_negative_int(int(value), name="value")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _non_empty_str(value: str) -> str:
    if value == "":
        raise argparse.ArgumentTypeError("value must be non-empty.")
    return value


def _unit_interval_arg(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("value must be between 0 and 1.")
    return parsed


if __name__ == "__main__":
    main()
