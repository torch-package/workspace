"""Materialize the pinned WMT19/Qwen source-text-speaker grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, cast

from anydataset import AnyDataset
from anydataset.dataset import MapStyleABC, OrderedIndexView
from anydataset.store import (
    MaterializationStatus,
    MaterializedModalityBinding,
    MaterializedViewAccess,
    ViewMaterializationOptions,
)
from anydataset.types import (
    AudioMeta,
    AudioReq,
    AudioView,
    Lang,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextReq,
    TextView,
)

from scripts._io import write_json
from zhuyin._runtime import resolve
from zhuyin._runtime_bindings import QWEN_SPEECH_OVERRIDES, qwen_speech_entry
from zhuyin.datasets.wmt19 import wmt19
from zhuyin.datasets.wmt19._qwen_translation_speech import (
    qwen_speech_provider_id,
)
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    SPEAKER_GRID_V2_PROVIDER_ID,
    published_speaker_grid_variant,
    speaker_grid_manifest_path,
    speaker_grid_root,
    speaker_grid_summary_manifest_path,
)

DEFAULT_SPEAKERS = ("vivian", "ryan")
DEFAULT_ROLES = (Role.SOURCE, Role.TARGET)
DEFAULT_LIMIT = 10_000
DEFAULT_BATCH_SIZE = 32
DEFAULT_NUM_WORKERS = 4
DEFAULT_PREFETCH_FACTOR = 2
DEFAULT_WRITE_WORKERS = 2
DEFAULT_WRITE_PREFETCH = 4
DEFAULT_FRAGMENT_SAMPLES = 64
DEFAULT_SOURCE_FILTER = wmt19.Filter.DEFAULT

LEGACY_PROVIDER_ID = "qwen-tts-speaker-grid-opus"
PROVIDER_ID = qwen_speech_provider_id(
    prefix="qwen-tts-speaker-grid-opus-v2",
    adapter="workspace-wmt19-qwen-speaker-grid-v2",
)
if PROVIDER_ID != SPEAKER_GRID_V2_PROVIDER_ID:
    raise RuntimeError("Qwen speaker-grid provider identity drifted from its resource binding.")
DATASET_ID = "wmt19-qwen-speaker-grid-v2"
INPUT_SCHEMA = "workspace-wmt19-qwen-speaker-grid-input-v2"


class ProviderFactory(Protocol):
    def __call__(self, device: str, /) -> object: ...


@dataclass(frozen=True)
class SourceRow:
    """Stable WMT19 source identity used by materialization and its manifest."""

    source_index: int
    sample_id: str


@dataclass(frozen=True)
class SpeakerGridConfig:
    """Resolved logical and execution options for one grid operation."""

    command: Literal["status", "produce"]
    output_dir: Path
    split: str
    source_filter: wmt19.Filter | None
    offset: int
    limit: int
    roles: tuple[Role, ...]
    speaker_ids: tuple[str, ...]
    report: Path | None = None
    staging_dir: Path | None = None
    devices: str = "auto"
    explicit_devices: tuple[str, ...] = ()
    cache_dir: Path | None = None
    local_files_only: bool = True
    batch_size: int = DEFAULT_BATCH_SIZE
    num_workers: int = DEFAULT_NUM_WORKERS
    prefetch_factor: int | None = DEFAULT_PREFETCH_FACTOR
    write_workers: int = DEFAULT_WRITE_WORKERS
    write_prefetch: int | None = DEFAULT_WRITE_PREFETCH
    max_shard_samples: int = 100_000
    fragment_samples: int = DEFAULT_FRAGMENT_SAMPLES
    max_new_samples: int | None = None

    @property
    def selected_devices(self) -> str | tuple[str, ...]:
        return self.explicit_devices or self.devices


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_args(parse_args(argv))
    summary = run(config)
    if config.report is not None:
        write_json(config.report, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def run(config: SpeakerGridConfig) -> dict[str, object]:
    """Inspect or advance one pinned speaker-grid materialization."""

    factory = SpeakerGridDatasetFactory(
        split=config.split,
        source_filter=config.source_filter,
        offset=config.offset,
        limit=config.limit,
        roles=config.roles,
        speaker_ids=config.speaker_ids,
    )
    started = time.perf_counter()
    if config.command == "status":
        status = _binding(
            config,
            factory,
            access=MaterializedViewAccess.READ,
        ).status(_options(config))
    else:
        _reject_legacy_produce(config.output_dir)
        runtime = resolve(
            qwen_speech_entry(),
            config.selected_devices,
            overrides=QWEN_SPEECH_OVERRIDES,
        )
        provider: ProviderFactory = runtime.implementations[0](
            config.speaker_ids,
            cache_dir=config.cache_dir,
            local_files_only=config.local_files_only,
            provider_id=PROVIDER_ID,
        )
        status = _binding(
            config,
            factory,
            access=MaterializedViewAccess.WRITE,
            provider_factory=provider,
        ).produce(
            _options(config),
            device=runtime.devices,
            max_new_samples=config.max_new_samples,
        )
        if status.sealed:
            _publish_manifest(config, factory.source_rows, status)
    return {
        "command": config.command,
        "config": _report_config(config),
        "provider_id": PROVIDER_ID,
        "status": status.to_dict(),
        "seconds": time.perf_counter() - started,
    }


def _binding(
    config: SpeakerGridConfig,
    dataset_factory: SpeakerGridDatasetFactory,
    *,
    access: MaterializedViewAccess,
    provider_factory: ProviderFactory | None = None,
) -> MaterializedModalityBinding:
    text_ref = (Role.DEFAULT, Modality.TEXT)
    audio_ref = (Role.DEFAULT, Modality.AUDIO)
    return MaterializedModalityBinding(
        config.output_dir,
        access=access,
        dataset_factory=dataset_factory,
        provider_factory=provider_factory,
        staging_dir=config.staging_dir,
        split=config.split,
        dataset_id=DATASET_ID,
        input_id_factory=speaker_grid_input_id,
        provider_id=PROVIDER_ID,
        output=AudioView.FILE,
        keep_schema={
            text_ref: TextReq(
                views=frozenset({TextView.TEXT, TextView.SPEAKERS}),
                meta=frozenset({TextMeta.SOURCE_INDEX, TextMeta.LANG}),
            )
        },
        schema={
            text_ref: TextReq(
                views=frozenset({TextView.TEXT, TextView.SPEAKERS}),
                meta=frozenset({TextMeta.SOURCE_INDEX, TextMeta.LANG}),
            ),
            audio_ref: AudioReq(
                views=frozenset({AudioView.FILE}),
                meta=frozenset({AudioMeta.DURATION, AudioMeta.SPEAKER_ID}),
            ),
        },
        roles=frozenset({Role.DEFAULT}),
    )


def _options(config: SpeakerGridConfig) -> ViewMaterializationOptions:
    return ViewMaterializationOptions(
        max_shard_samples=config.max_shard_samples,
        fragment_samples=config.fragment_samples,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        prefetch_factor=config.prefetch_factor,
        write_workers=config.write_workers,
        write_prefetch=config.write_prefetch,
    )


@dataclass
class SpeakerGridDatasetFactory:
    """Reopen one WMT19 view while freezing its ordered source identity."""

    split: str
    source_filter: wmt19.Filter | None
    offset: int
    limit: int
    roles: tuple[Role, ...]
    speaker_ids: tuple[str, ...]
    _source_rows: tuple[SourceRow, ...] | None = field(
        default=None,
        init=False,
        repr=False,
    )

    @property
    def source_rows(self) -> tuple[SourceRow, ...]:
        if self._source_rows is None:
            raise RuntimeError("speaker-grid source snapshot has not been opened.")
        return self._source_rows

    def __call__(self) -> SpeakerGridDataset:
        source = WMT19TextFactory(self.split, self.source_filter)()
        try:
            dataset = SpeakerGridDataset(
                source,
                split=self.split,
                source_filter=self.source_filter,
                offset=self.offset,
                limit=self.limit,
                roles=self.roles,
                speaker_ids=self.speaker_ids,
            )
        except BaseException:
            _close(source)
            raise
        if self._source_rows is None:
            self._source_rows = dataset.source_rows
        elif self._source_rows != dataset.source_rows:
            dataset.close()
            raise ValueError("WMT19 speaker-grid source snapshot changed between opens.")
        return dataset


@dataclass(frozen=True)
class WMT19TextFactory:
    split: str
    source_filter: wmt19.Filter | None

    def __call__(self) -> MapStyleABC:
        if self.source_filter is None:
            return wmt19.raw(split=self.split)
        return wmt19.load(split=self.split, filter=self.source_filter)


class SpeakerGridDataset(MapStyleABC):
    """Flat text-major Qwen tasks over one frozen WMT19 source prefix."""

    def __init__(
        self,
        dataset: MapStyleABC,
        *,
        split: str,
        source_filter: wmt19.Filter | None,
        offset: int,
        limit: int,
        roles: tuple[Role, ...],
        speaker_ids: tuple[str, ...],
    ) -> None:
        self.split = _non_empty_str(split)
        self.source_filter = source_filter
        self.roles = _roles(roles)
        self.speaker_ids = _speaker_ids(speaker_ids)
        start = _non_negative_int(offset, name="offset")
        count = min(_positive_int(limit, name="limit"), max(0, len(dataset) - start))
        if count == 0:
            raise ValueError(
                "WMT19 speaker-grid source selection is empty; adjust offset, limit, "
                "split, or source filter."
            )
        self.sources = OrderedIndexView(dataset, tuple(range(start, start + count)))
        self.source_rows = tuple(
            SourceRow(
                source_index=self.sources.global_index(index),
                sample_id=_sample_id(self.sources, index),
            )
            for index in range(len(self.sources))
        )
        self._closed = False

    def __len__(self) -> int:
        self._ensure_open()
        return len(self.source_rows) * len(self.roles) * len(self.speaker_ids)

    def __getitem__(self, index: int) -> Sample:
        self._ensure_open()
        position = _position(index, len(self))
        task = speaker_grid_task(
            position,
            roles=self.roles,
            speaker_ids=self.speaker_ids,
        )
        source = self.sources[task.source_position]
        row = self.source_rows[task.source_position]
        text = _text_item(source[task.role, Modality.TEXT], task.role)
        return {
            (Role.DEFAULT, Modality.TEXT): TextItem(
                views={
                    TextView.TEXT: text.text(),
                    TextView.SPEAKERS: task.speaker_id,
                },
                meta={
                    **text.meta,
                    TextMeta.SOURCE_INDEX: row.source_index,
                    TextMeta.LANG: _role_lang(task.role),
                },
            )
        }

    def sample_id(self, index: int) -> str:
        position = _position(index, len(self))
        task = speaker_grid_task(
            position,
            roles=self.roles,
            speaker_ids=self.speaker_ids,
        )
        source_id = self.source_rows[task.source_position].sample_id
        return f"{source_id}:{task.role.value}:{task.speaker_id}"

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        value = getattr(self.sources.dataset, "sealed", True)
        if type(value) is not bool:
            raise TypeError("WMT19 source sealed must be a boolean.")
        return value

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.sources.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("SpeakerGridDataset is closed.")


@dataclass(frozen=True)
class SpeakerGridTask:
    source_position: int
    role: Role
    speaker_id: str


def speaker_grid_task(
    flat_index: int,
    *,
    roles: tuple[Role, ...],
    speaker_ids: tuple[str, ...],
) -> SpeakerGridTask:
    position = _non_negative_int(flat_index, name="flat_index")
    task_count = len(roles) * len(speaker_ids)
    source_position, task_index = divmod(position, task_count)
    role_index, speaker_index = divmod(task_index, len(speaker_ids))
    return SpeakerGridTask(
        source_position=source_position,
        role=roles[role_index],
        speaker_id=speaker_ids[speaker_index],
    )


def speaker_grid_input_id(dataset: object) -> str:
    if not isinstance(dataset, SpeakerGridDataset):
        raise TypeError("speaker-grid input identity requires SpeakerGridDataset.")
    payload = {
        "schema": INPUT_SCHEMA,
        "source": {
            "dataset": "wmt19",
            "split": dataset.split,
            "filter": _filter_name(dataset.source_filter),
            "rows": [
                {"sample_id": row.sample_id, "source_index": row.source_index}
                for row in dataset.source_rows
            ],
        },
        "roles": [role.value for role in dataset.roles],
        "speaker_ids": list(dataset.speaker_ids),
    }
    return _semantic_id("wmt19-qwen-speaker-grid-input-v2", payload)


def _publish_manifest(
    config: SpeakerGridConfig,
    source_rows: tuple[SourceRow, ...],
    status: MaterializationStatus,
) -> None:
    entries = tuple(_manifest_entries(config, source_rows))
    if len(entries) != status.completed_samples:
        raise ValueError(
            f"speaker-grid manifest has {len(entries)} cells but materialized store has "
            f"{status.completed_samples}."
        )
    manifest_payload = _jsonl_payload(entries)
    summary = {
        "schema": "workspace-wmt19-qwen-speaker-grid-manifest-v2",
        "dataset_id": DATASET_ID,
        "input_id": _semantic_id(
            "wmt19-qwen-speaker-grid-input-v2",
            {
                "schema": INPUT_SCHEMA,
                "source": {
                    "dataset": "wmt19",
                    "split": config.split,
                    "filter": _filter_name(config.source_filter),
                    "rows": [
                        {"sample_id": row.sample_id, "source_index": row.source_index}
                        for row in source_rows
                    ],
                },
                "roles": [role.value for role in config.roles],
                "speaker_ids": list(config.speaker_ids),
            },
        ),
        "provider_id": PROVIDER_ID,
        "output": AudioView.FILE.value,
        "source_count": len(source_rows),
        "flat_sample_count": len(entries),
        "manifest_sha256": hashlib.sha256(manifest_payload).hexdigest(),
        "roles": [role.value for role in config.roles],
        "speaker_ids": list(config.speaker_ids),
    }
    summary_payload = (
        json.dumps(
            summary,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    _publish_sidecars(
        speaker_grid_manifest_path(config.output_dir),
        manifest_payload,
        speaker_grid_summary_manifest_path(config.output_dir),
        summary_payload,
    )


def _manifest_entries(
    config: SpeakerGridConfig,
    source_rows: tuple[SourceRow, ...],
) -> Sequence[dict[str, object]]:
    entries: list[dict[str, object]] = []
    total = len(source_rows) * len(config.roles) * len(config.speaker_ids)
    for flat_index in range(total):
        task = speaker_grid_task(
            flat_index,
            roles=config.roles,
            speaker_ids=config.speaker_ids,
        )
        source = source_rows[task.source_position]
        entries.append(
            {
                "flat_index": flat_index,
                "source_index": source.source_index,
                "sample_id": source.sample_id,
                "role": task.role.value,
                "speaker_id": task.speaker_id,
            }
        )
    return entries


def _reject_legacy_produce(root: Path) -> None:
    if not (root / ".ready").is_file():
        return
    dataset = AnyDataset.from_store(root, views=())
    try:
        manifest = getattr(dataset.dataset, "manifest", None)
        provenance = getattr(manifest, "provenance", {})
        provider_id = provenance.get("provider_id") if isinstance(provenance, Mapping) else None
    finally:
        _close(dataset)
    if provider_id == LEGACY_PROVIDER_ID:
        raise RuntimeError(
            "legacy qwen-tts-speaker-grid-opus stores are read-only; choose the "
            "versioned v2 output path for new production."
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    status = commands.add_parser("status")
    produce = commands.add_parser("produce")
    for command in (status, produce):
        _add_source_args(command)
    _add_execution_args(produce)
    return parser.parse_args(argv)


def _add_source_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-dir", type=Path)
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
    )
    parser.add_argument("--offset", type=_non_negative_int_arg, default=0)
    parser.add_argument("--limit", type=_positive_int_arg, default=DEFAULT_LIMIT)
    parser.add_argument("--role", action="append", type=_role)
    parser.add_argument("--speaker-id", action="append", type=_non_empty_str)
    parser.add_argument("--report", type=Path)
    parser.set_defaults(source_filter=DEFAULT_SOURCE_FILTER)


def _add_execution_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--staging-dir", type=Path)
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--device", action="append", type=_non_empty_str)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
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
        "--fragment-samples",
        type=_positive_int_arg,
        default=DEFAULT_FRAGMENT_SAMPLES,
    )
    parser.add_argument("--max-new-samples", type=_positive_int_arg)


def config_from_args(args: argparse.Namespace) -> SpeakerGridConfig:
    roles = DEFAULT_ROLES if args.role is None else _roles(tuple(args.role))
    speakers = DEFAULT_SPEAKERS if args.speaker_id is None else _speaker_ids(tuple(args.speaker_id))
    output = speaker_grid_root(
        args.output_dir,
        variant=_published_variant(
            split=args.split,
            source_filter=args.source_filter,
            offset=args.offset,
            limit=args.limit,
            roles=roles,
            speaker_ids=speakers,
        ),
    )
    produce = args.command == "produce"
    num_workers = args.num_workers if produce else DEFAULT_NUM_WORKERS
    write_workers = args.write_workers if produce else DEFAULT_WRITE_WORKERS
    return SpeakerGridConfig(
        command=args.command,
        output_dir=output,
        split=args.split,
        source_filter=args.source_filter,
        offset=args.offset,
        limit=args.limit,
        roles=roles,
        speaker_ids=speakers,
        report=args.report,
        staging_dir=args.staging_dir if produce else None,
        devices=args.devices if produce else "auto",
        explicit_devices=tuple(args.device or ()) if produce else (),
        cache_dir=args.cache_dir if produce else None,
        local_files_only=args.local_files_only if produce else True,
        batch_size=args.batch_size if produce else DEFAULT_BATCH_SIZE,
        num_workers=num_workers,
        prefetch_factor=(None if num_workers == 0 else args.prefetch_factor)
        if produce
        else DEFAULT_PREFETCH_FACTOR,
        write_workers=write_workers,
        write_prefetch=(None if write_workers == 0 else args.write_prefetch)
        if produce
        else DEFAULT_WRITE_PREFETCH,
        max_shard_samples=args.max_shard_samples if produce else 100_000,
        fragment_samples=(args.fragment_samples if produce else DEFAULT_FRAGMENT_SAMPLES),
        max_new_samples=args.max_new_samples if produce else None,
    )


def _published_variant(
    *,
    split: str,
    source_filter: wmt19.Filter | None,
    offset: int,
    limit: int,
    roles: tuple[Role, ...],
    speaker_ids: tuple[str, ...],
) -> str:
    return published_speaker_grid_variant(
        split=split,
        source_filter=_filter_name(source_filter),
        offset=offset,
        limit=limit,
        roles=roles,
        speaker_ids=speaker_ids,
        provider_id=PROVIDER_ID,
    )


def _semantic_id(prefix: str, value: Mapping[str, object]) -> str:
    encoded = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


def _jsonl_payload(values: Sequence[Mapping[str, object]]) -> bytes:
    return "".join(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n"
        for value in values
    ).encode("utf-8")


def _publish_sidecars(
    manifest_path: Path,
    manifest_payload: bytes,
    summary_path: Path,
    summary_payload: bytes,
) -> None:
    if manifest_path.parent != summary_path.parent:
        raise ValueError("speaker-grid sidecars must share one parent directory.")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    staged_manifest = _stage_bytes(manifest_path, manifest_payload)
    staged_summary = _stage_bytes(summary_path, summary_payload)
    try:
        # The digest-bearing summary makes an interrupted two-file publish
        # detectably inconsistent until the matching JSONL replacement lands.
        os.replace(staged_summary, summary_path)
        staged_summary = None
        os.replace(staged_manifest, manifest_path)
        staged_manifest = None
    finally:
        if staged_manifest is not None:
            staged_manifest.unlink(missing_ok=True)
        if staged_summary is not None:
            staged_summary.unlink(missing_ok=True)


def _stage_bytes(path: Path, payload: bytes) -> Path:
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        return Path(stream.name)


def _report_config(config: SpeakerGridConfig) -> dict[str, object]:
    value: dict[str, object] = {
        "output_dir": str(config.output_dir),
        "split": config.split,
        "source_filter": _filter_name(config.source_filter),
        "offset": config.offset,
        "limit": config.limit,
        "roles": [role.value for role in config.roles],
        "speaker_ids": list(config.speaker_ids),
    }
    if config.command == "produce":
        value.update(
            {
                "devices": config.selected_devices,
                "batch_size": config.batch_size,
                "num_workers": config.num_workers,
                "prefetch_factor": config.prefetch_factor,
                "write_workers": config.write_workers,
                "write_prefetch": config.write_prefetch,
                "fragment_samples": config.fragment_samples,
                "max_new_samples": config.max_new_samples,
            }
        )
    return value


def _sample_id(dataset: OrderedIndexView, index: int) -> str:
    method = getattr(dataset.dataset, "sample_id", None)
    if callable(method):
        source_index = dataset.indices[index]
        value = method(source_index)
        if not isinstance(value, str) or not value:
            raise ValueError("WMT19 sample_id() must return a non-empty string.")
        return value
    return f"wmt19:{dataset.global_index(index)}"


def _role(value: str) -> Role:
    try:
        role = Role(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("role must be source or target") from exc
    if role not in {Role.SOURCE, Role.TARGET}:
        raise argparse.ArgumentTypeError("role must be source or target")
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
    return tuple(_non_empty_str(value) for value in values)


def _text_item(value: object, role: Role) -> TextItem:
    if not isinstance(value, TextItem):
        raise TypeError(f"{role.value} text entry must be a TextItem.")
    return value


def _role_lang(role: Role) -> Lang:
    if role is Role.SOURCE:
        return Lang.ZH
    if role is Role.TARGET:
        return Lang.EN
    raise ValueError(f"speaker-grid role {role.value!r} has no language.")


def _filter_name(value: wmt19.Filter | None) -> str | None:
    return None if value is None else value.value


def _position(value: object, length: int) -> int:
    if type(value) is not int:
        raise TypeError("speaker-grid index must be an integer.")
    index = cast(int, value)
    if index < 0:
        index += length
    if index < 0 or index >= length:
        raise IndexError(index)
    return index


def _positive_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _non_negative_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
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
    if not isinstance(value, str) or not value:
        raise argparse.ArgumentTypeError("value must be non-empty.")
    return value


def _close(value: object) -> None:
    close = getattr(value, "close", None)
    if callable(close):
        close()
        return
    dataset = getattr(value, "dataset", None)
    nested = getattr(dataset, "close", None)
    if callable(nested):
        nested()


if __name__ == "__main__":
    main()
