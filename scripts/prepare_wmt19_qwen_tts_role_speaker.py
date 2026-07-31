"""Materialize WMT19 source/target texts with Qwen TTS role-speaker expansion.

The script expands each WMT19 TTS sample into a flat set of Qwen TTS tasks:
one task per selected text role and speaker id. For the default source/target
roles and two speakers, 10,000 WMT19 samples become 40,000 generated audio rows.

The output store is intentionally flat for robust parallel materialization and
resume. Production defaults encode Ogg/Opus file payloads and expand 10,000
WMT19 samples into 40,000 source/target-by-speaker rows. A side manifest records
the source sample, role, and speaker for every flat row so downstream codec
preparation can regroup rows by source_index.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from _qwen_tts_speech import QWEN_AUDIO_FORMATS, QwenProviderFactory
from _wmt19_tts_io import Stage, is_ready_store, ready_stage, store_sample_count, write_json
from _wmt19_tts_io import stage as new_stage
from _wmt19_tts_store import StoreFactory, resolve_root
from anydataset.dataset import MapStyleABC
from anydataset.store import ModalityMaterializer
from anydataset.types import Modality, Role, Sample, TextItem, TextMeta, TextReq, TextView

from zhuyin.datasets.wmt19_tts import WMT19_TTS
from zhuyin.env import context, datasets_home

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
QWEN_TTS_DATASETS_HOME_ENV = "WMT19_QWEN_TTS_DATASETS_HOME"


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        configure_args(args)

        started_at = time.perf_counter()
        stage = write_role_speaker_store(args)
        summary = {
            "config": run_config(args),
            "stage": stage,
            "seconds": time.perf_counter() - started_at,
        }
        args.reports_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.reports_dir / "prepare_wmt19_qwen_tts_role_speaker_summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def write_role_speaker_store(args: argparse.Namespace) -> Stage:
    if is_ready_store(args.output_dir):
        write_manifest(args)
        return ready_stage("qwen_tts_role_speaker", args.output_dir)

    start = time.perf_counter()
    try:
        ModalityMaterializer(
            args.output_dir,
            split=args.split,
            max_shard_samples=args.max_shard_samples,
            commit_samples=args.commit_samples,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            write_workers=args.write_workers,
            write_prefetch=args.write_prefetch,
            keep_schema={
                (Role.DEFAULT, Modality.TEXT): TextReq(
                    views=frozenset({TextView.TEXT, TextView.SPEAKERS}),
                    meta=frozenset({TextMeta.SOURCE_INDEX}),
                )
            },
            input_id=(
                f"wmt19-qwen-role-speaker-{args.split}-"
                f"{args.offset}-{args.limit}-"
                f"{','.join(role.value for role in args.roles)}-"
                f"{','.join(args.speaker_id)}"
            ),
            provider_id=f"qwen-tts-role-speaker-{args.audio_format}",
        ).write(
            dataset_factory=RoleSpeakerDatasetFactory(
                root=args.root,
                split=args.split,
                offset=args.offset,
                limit=args.limit,
                roles=tuple(args.roles),
                speaker_ids=tuple(args.speaker_id),
            ),
            provider_factory=QwenProviderFactory(
                model=args.model,
                default_language=args.language,
                runtime_kwargs=runtime_kwargs(args),
                load_options=load_options(args),
                audio_format=args.audio_format,
                opus_compression_level=args.opus_compression_level,
            ),
            devices=tuple(args.device) if args.device else args.devices,
        )
    except OSError as exc:
        if exc.errno == errno.ENOTEMPTY and is_ready_store(args.output_dir):
            write_manifest(args)
            return ready_stage("qwen_tts_role_speaker", args.output_dir)
        raise
    write_manifest(args)
    return new_stage(
        "qwen_tts_role_speaker",
        args.output_dir,
        seconds=time.perf_counter() - start,
        sample_count=store_sample_count(args.output_dir),
    )


@dataclass(frozen=True)
class RoleSpeakerDatasetFactory:
    root: Path | None
    split: str
    offset: int
    limit: int
    roles: tuple[Role, ...]
    speaker_ids: tuple[str, ...]

    def __call__(self) -> RoleSpeakerDataset:
        return RoleSpeakerDataset(
            StoreFactory(self.root, self.split, text_only=True)(),
            offset=self.offset,
            limit=self.limit,
            roles=self.roles,
            speaker_ids=self.speaker_ids,
        )


class RoleSpeakerDataset:
    """Flat WMT19 role-speaker task view for Qwen TTS materialization."""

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
        task = role_speaker_task(
            index,
            roles=self.roles,
            speaker_ids=self.speaker_ids,
        )
        source_index = self.offset + task.source_index
        source_sample = self.dataset[source_index]
        text = _text_item(source_sample[task.role, Modality.TEXT], task.role)
        meta = dict(text.meta)
        meta[TextMeta.SOURCE_INDEX] = source_index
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
class RoleSpeakerTask:
    source_index: int
    role: Role
    speaker_id: str


def role_speaker_task(
    flat_index: int,
    *,
    roles: tuple[Role, ...],
    speaker_ids: tuple[str, ...],
) -> RoleSpeakerTask:
    if flat_index < 0:
        raise IndexError("flat_index must be non-negative.")
    task_count = len(roles) * len(speaker_ids)
    source_index, task_index = divmod(flat_index, task_count)
    role_index, speaker_index = divmod(task_index, len(speaker_ids))
    return RoleSpeakerTask(
        source_index=source_index,
        role=roles[role_index],
        speaker_id=speaker_ids[speaker_index],
    )


def write_manifest(args: argparse.Namespace) -> None:
    source_count = role_speaker_source_count(args)
    entries = []
    total = source_count * len(args.roles) * len(args.speaker_id)
    roles = tuple(args.roles)
    speakers = tuple(args.speaker_id)
    for flat_index in range(total):
        task = role_speaker_task(flat_index, roles=roles, speaker_ids=speakers)
        entries.append(
            {
                "flat_index": flat_index,
                "source_index": args.offset + task.source_index,
                "role": task.role.value,
                "speaker_id": task.speaker_id,
            }
        )
    manifest = {
        "dataset": WMT19_TTS,
        "root": str(args.root),
        "split": args.split,
        "offset": args.offset,
        "limit": args.limit,
        "source_count": source_count,
        "roles": [role.value for role in args.roles],
        "speaker_ids": list(args.speaker_id),
        "audio_format": args.audio_format,
        "output_dir": str(args.output_dir),
        "flat_sample_count": total,
        "entries": entries,
    }
    args.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with args.manifest_jsonl_path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")


def role_speaker_source_count(args: argparse.Namespace) -> int:
    dataset = StoreFactory(args.root, args.split, text_only=True)()
    available = max(0, len(dataset) - args.offset)
    return min(args.limit, available)


def configure_args(args: argparse.Namespace) -> None:
    args.root = resolve_root(args.root)
    args.output_dir = args.output_dir.expanduser()
    args.reports_dir = args.output_dir / "reports"
    args.manifest_path = args.output_dir / "role_speaker_manifest.json"
    args.manifest_jsonl_path = args.output_dir / "role_speaker_manifest.jsonl"


def run_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "root": str(args.root),
        "output_dir": str(args.output_dir),
        "manifest_path": str(args.manifest_path),
        "split": args.split,
        "offset": args.offset,
        "limit": args.limit,
        "roles": [role.value for role in args.roles],
        "speaker_ids": list(args.speaker_id),
        "devices": tuple(args.device) if args.device else args.devices,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "prefetch_factor": args.prefetch_factor,
        "write_workers": args.write_workers,
        "write_prefetch": args.write_prefetch,
        "commit_samples": args.commit_samples,
        "audio_format": args.audio_format,
        "opus_compression_level": args.opus_compression_level,
        "model": args.model,
        "language": args.language,
    }


def load_options(args: argparse.Namespace) -> dict[str, object]:
    options: dict[str, object] = {}
    if args.device_map is not None:
        options["device_map"] = args.device_map
    if args.dtype is not None:
        options["torch_dtype"] = _torch_dtype(args.dtype)
    if args.attn_implementation is not None:
        options["attn_implementation"] = args.attn_implementation
    return options


def runtime_kwargs(args: argparse.Namespace) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if args.top_k is not None:
        kwargs["top_k"] = args.top_k
    if args.top_p is not None:
        kwargs["top_p"] = args.top_p
    if args.temperature is not None:
        kwargs["temperature"] = args.temperature
    return kwargs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--split", default="train")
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
    args = parser.parse_args(argv)
    if args.role is None:
        args.roles = DEFAULT_ROLES
    else:
        args.roles = tuple(args.role)
    if args.speaker_id is None:
        args.speaker_id = list(DEFAULT_SPEAKERS)
    if args.output_dir is None:
        args.output_dir = (
            _qwen_tts_datasets_home()
            / "wmt19_qwen_tts_role_speaker"
            / f"{args.split}_{args.offset}_{args.limit}"
        )
    if args.num_workers == 0:
        args.prefetch_factor = None
    if args.write_workers == 0:
        args.write_prefetch = None
    return args


def _qwen_tts_datasets_home() -> Path:
    value = os.environ.get(QWEN_TTS_DATASETS_HOME_ENV)
    if value is None:
        return datasets_home()
    if not value:
        raise ValueError(f"{QWEN_TTS_DATASETS_HOME_ENV} must not be empty.")
    return Path(value).expanduser()


def _role(value: str) -> Role:
    try:
        role = Role(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("role must be one of: source, target, default") from exc
    if role is Role.DEFAULT:
        raise argparse.ArgumentTypeError("default role is reserved for generated flat tasks.")
    return role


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
