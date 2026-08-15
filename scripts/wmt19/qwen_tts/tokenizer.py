"""Inspect or produce an audio-tokenizer view over a Qwen speaker grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from anydataset.runtime import resolve_devices
from anydataset.store import (
    MaterializationStatus,
    MaterializedViewAccess,
    MaterializedViewBinding,
    ViewMaterializationOptions,
    inspect_store,
)
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioReq,
    AudioView,
    Modality,
    Role,
    TextMeta,
    TextReq,
    TextView,
)

from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin._model_factories import audio_tokenizer_factory
from zhuyin.datasets.wmt19 import SpeakerGridTokenizer, qwen_speaker_grid
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    load_speaker_grid_manifest,
    published_speaker_grid_variant,
    speaker_grid_manifest_path,
    speaker_grid_root,
)
from zhuyin.env import context

Command = Literal["status", "produce"]
RECOVERY_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class TokenizerConfig:
    """Typed configuration for one Qwen speaker-grid tokenizer operation."""

    command: Command
    input_root: Path
    output_root: Path
    tokenizer: SpeakerGridTokenizer
    split: str
    devices: str
    max_shard_samples: int
    batch_size: int
    num_workers: int
    read_prefetch: int | None
    write_workers: int
    write_prefetch: int | None


@dataclass(frozen=True)
class StoreDatasetFactory:
    """Open flat cells only while the pinned source manifest still matches."""

    root: Path
    split: str
    manifest_digest: str
    universe_id: str

    def __call__(self) -> Any:
        observed = _manifest_contract(self.root, split=self.split)
        if observed["manifest_digest"] != self.manifest_digest:
            raise ValueError("Qwen tokenizer source manifest changed before materialization.")
        grid = qwen_speaker_grid(root=self.root, split=self.split).load()
        try:
            if grid.cells.universe_id() != self.universe_id:
                raise ValueError(
                    "Qwen tokenizer source universe changed before materialization."
                )
            return grid.cells
        except BaseException:
            grid.close()
            raise


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        config = config_from_args(args)
        started_at = time.perf_counter()
        summary = run(config)
        summary["seconds"] = time.perf_counter() - started_at
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def run(config: TokenizerConfig) -> dict[str, object]:
    if config.command == "status":
        return status(config)
    if config.command == "produce":
        return produce(config)
    raise ValueError(f"unsupported Qwen tokenizer command: {config.command!r}.")


def status(config: TokenizerConfig) -> dict[str, object]:
    """Inspect provenance and coverage without loading a tokenizer model."""

    _validate_roots(config.input_root, config.output_root)
    source = _manifest_contract(config.input_root, split=config.split)
    binding = _binding(config, source=source, access=MaterializedViewAccess.READ)
    materialization = binding.status()
    if materialization.sealed:
        _validate_published_manifest(config, source=source, recover=False)
        _validate_tokenizer_grid(
            config.tokenizer,
            root=config.output_root,
            split=config.split,
        )
    return _summary(config, materialization, source=source)


def produce(config: TokenizerConfig) -> dict[str, object]:
    """Produce the complete grid through a manifest-bound resumable run."""

    _validate_roots(config.input_root, config.output_root)
    source = _manifest_contract(config.input_root, split=config.split)
    binding = _binding(config, source=source, access=MaterializedViewAccess.READ)
    marker = _recovery_marker(config.output_root)
    recovery = _recovery_contract(config, source=source, binding=binding)
    initial = binding.status()
    if initial.sealed:
        _validate_published_manifest(
            config,
            source=source,
            recover=marker.is_file(),
        )
        _validate_tokenizer_grid(
            config.tokenizer,
            root=config.output_root,
            split=config.split,
        )
        marker.unlink(missing_ok=True)
        return _summary(config, initial, source=source)
    if initial.completed_samples and not marker.is_file():
        raise ValueError(
            "incomplete Qwen tokenizer materialization has no source recovery contract."
        )
    devices = resolve_devices(config.devices)
    _write_or_validate_recovery(marker, recovery)

    options = ViewMaterializationOptions(
        max_shard_samples=config.max_shard_samples,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        prefetch_factor=config.read_prefetch,
        write_workers=config.write_workers,
        write_prefetch=config.write_prefetch,
    )
    write_binding = _binding(
        config,
        source=source,
        access=MaterializedViewAccess.WRITE,
        provider_factory=audio_tokenizer_factory(config.tokenizer.value),
    )
    write_binding.produce(
        options,
        device=devices,
    )
    materialization = binding.status(options)
    if not materialization.sealed:
        raise RuntimeError("Qwen tokenizer materialization did not seal the complete grid.")
    _validate_published_manifest(config, source=source, recover=True)
    _validate_tokenizer_grid(
        config.tokenizer,
        root=config.output_root,
        split=config.split,
    )
    marker.unlink(missing_ok=True)
    return _summary(config, materialization, source=source)


def prepare_tokenizer(config: TokenizerConfig) -> Path:
    """Compatibility-free typed producer helper used by Python callers."""

    if config.command != "produce":
        raise ValueError("prepare_tokenizer requires a produce config.")
    produce(config)
    return config.output_root


def materialize_qwen_tts_tokenizer_grid(
    *,
    input_root: str | PathLike[str],
    output_root: str | PathLike[str],
    tokenizer: SpeakerGridTokenizer | str,
    split: str = "train",
    devices: str = "auto",
    max_shard_samples: int = 100_000,
    batch_size: int | None = None,
    num_workers: int = 4,
    read_prefetch: int | None = 2,
    write_workers: int = 4,
    write_prefetch: int | None = 8,
) -> Path:
    config = tokenizer_config(
        command="produce",
        input_root=input_root,
        output_root=output_root,
        tokenizer=tokenizer,
        split=split,
        devices=devices,
        max_shard_samples=max_shard_samples,
        batch_size=batch_size,
        num_workers=num_workers,
        read_prefetch=read_prefetch,
        write_workers=write_workers,
        write_prefetch=write_prefetch,
    )
    return prepare_tokenizer(config)


def tokenizer_config(
    *,
    command: Command = "produce",
    input_root: str | PathLike[str],
    output_root: str | PathLike[str],
    tokenizer: SpeakerGridTokenizer | str,
    split: str = "train",
    devices: str = "auto",
    max_shard_samples: int = 100_000,
    batch_size: int | None = None,
    num_workers: int = 4,
    read_prefetch: int | None = 2,
    write_workers: int = 4,
    write_prefetch: int | None = 8,
) -> TokenizerConfig:
    resolved_tokenizer = SpeakerGridTokenizer(tokenizer)
    resolved_num_workers = _non_negative_int(num_workers, name="num_workers")
    resolved_write_workers = _non_negative_int(write_workers, name="write_workers")
    resolved_batch_size = (
        1
        if batch_size is None and resolved_tokenizer is SpeakerGridTokenizer.LONGCAT
        else 8
        if batch_size is None
        else _positive_int(batch_size, name="batch_size")
    )
    return TokenizerConfig(
        command=command,
        input_root=Path(input_root).expanduser(),
        output_root=Path(output_root).expanduser(),
        tokenizer=resolved_tokenizer,
        split=_non_empty_string(split, name="split"),
        devices=_non_empty_string(devices, name="devices"),
        max_shard_samples=_positive_int(max_shard_samples, name="max_shard_samples"),
        batch_size=resolved_batch_size,
        num_workers=resolved_num_workers,
        read_prefetch=(
            None
            if resolved_num_workers == 0
            else _optional_positive_int(read_prefetch, name="read_prefetch")
        ),
        write_workers=resolved_write_workers,
        write_prefetch=(
            None
            if resolved_write_workers == 0
            else _optional_positive_int(write_prefetch, name="write_prefetch")
        ),
    )


def config_from_args(args: argparse.Namespace) -> TokenizerConfig:
    return tokenizer_config(
        command=args.command,
        input_root=speaker_grid_root(args.input_root, variant=args.variant),
        output_root=speaker_grid_root(
            args.output_root,
            tokenizer=args.tokenizer.value,
            variant=args.variant,
        ),
        tokenizer=args.tokenizer,
        split=args.split,
        devices=getattr(args, "devices", "auto"),
        max_shard_samples=getattr(args, "max_shard_samples", 100_000),
        batch_size=getattr(args, "batch_size", None),
        num_workers=getattr(args, "num_workers", 4),
        read_prefetch=getattr(args, "read_prefetch", 2),
        write_workers=getattr(args, "write_workers", 4),
        write_prefetch=getattr(args, "write_prefetch", 8),
    )


def run_config(config: TokenizerConfig) -> dict[str, object]:
    return {
        "command": config.command,
        "input_root": str(config.input_root),
        "output_root": str(config.output_root),
        "tokenizer": config.tokenizer.value,
        "split": config.split,
        "devices": config.devices,
        "max_shard_samples": config.max_shard_samples,
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "read_prefetch": config.read_prefetch,
        "write_workers": config.write_workers,
        "write_prefetch": config.write_prefetch,
    }


def _binding(
    config: TokenizerConfig,
    *,
    source: Mapping[str, object],
    access: MaterializedViewAccess = MaterializedViewAccess.READ,
    provider_factory: Any | None = None,
) -> MaterializedViewBinding:
    descriptor = audio_tokenizer_binding(config.tokenizer.value)
    return MaterializedViewBinding(
        output_dir=config.output_root,
        access=access,
        split=config.split,
        dataset_id=config.output_root.name,
        dataset_factory=StoreDatasetFactory(
            config.input_root,
            config.split,
            str(source["manifest_digest"]),
            str(source["universe_id"]),
        ),
        provider_factory=provider_factory,
        input_id=str(source["universe_id"]),
        provider_id=descriptor.provider_id,
        output=descriptor.output,
        keep_schema=flat_text_schema(),
        schema=_schema(descriptor.output),
    )


def flat_text_schema() -> dict[tuple[Role, Modality], TextReq]:
    return {
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT, TextView.SPEAKERS}),
            meta=frozenset({TextMeta.SOURCE_INDEX, TextMeta.LANG}),
        )
    }


def _schema(output: AudioView) -> dict[tuple[Role, Modality], AudioReq | TextReq]:
    return {
        (Role.DEFAULT, Modality.AUDIO): AudioReq(
            views=frozenset({output}),
            meta=frozenset({AudioMeta.DURATION, AudioMeta.SPEAKER_ID}),
        ),
        **flat_text_schema(),
    }


def _manifest_contract(root: Path, *, split: str) -> dict[str, object]:
    if not (root / ".ready").is_file():
        raise ValueError(f"Qwen tokenizer source store is not sealed: {root}.")
    speaker_ids, rows = load_speaker_grid_manifest(root)
    if any(row.sample_id is None for row in rows):
        raise ValueError(
            "Qwen tokenizer source manifest requires explicit sample_id values."
        )
    store = inspect_store(root)
    if store.split != split:
        raise ValueError("Qwen tokenizer source store split does not match.")
    path = speaker_grid_manifest_path(root)
    payload = path.read_bytes()
    sample_count = len(speaker_ids) * len(rows)
    if store.sample_count != sample_count:
        raise ValueError("Qwen tokenizer source manifest cell count does not match store.")
    with qwen_speaker_grid(root=root, split=split).load() as grid:
        universe_id = grid.cells.universe_id()
    if universe_id is None:
        raise ValueError(
            "Qwen tokenizer source store has no logical universe identity; "
            "rematerialize it before tokenization."
        )
    return {
        "schema_version": RECOVERY_SCHEMA_VERSION,
        "split": split,
        "manifest_digest": f"sha256:{hashlib.sha256(payload).hexdigest()}",
        "universe_id": universe_id,
        "sample_count": sample_count,
        "speaker_count": len(speaker_ids),
        "row_count": len(rows),
    }


def _recovery_contract(
    config: TokenizerConfig,
    *,
    source: Mapping[str, object],
    binding: MaterializedViewBinding,
) -> dict[str, object]:
    return {
        **source,
        "input_id": binding.input_id,
        "provider_id": binding.provider_id,
        "output": binding.output.value,
        "dataset_id": binding.dataset_id,
    }


def _recovery_marker(output_root: Path) -> Path:
    return output_root.parent / f".{output_root.name}.tokenizer-source.json"


def _write_or_validate_recovery(path: Path, expected: Mapping[str, object]) -> None:
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            observed = json.load(handle)
        if observed != expected:
            raise ValueError("Qwen tokenizer recovery source contract does not match.")
        return
    _write_json(path, expected)


def _validate_published_manifest(
    config: TokenizerConfig,
    *,
    source: Mapping[str, object],
    recover: bool,
) -> None:
    source_path = speaker_grid_manifest_path(config.input_root)
    target_path = speaker_grid_manifest_path(config.output_root)
    if target_path.exists():
        if target_path.read_bytes() != source_path.read_bytes():
            raise ValueError("Qwen tokenizer grid manifest differs from its source.")
    else:
        marker = _recovery_marker(config.output_root)
        if not recover or not marker.is_file():
            raise ValueError(
                "ready Qwen tokenizer store is missing its source manifest and "
                "has no valid recovery contract."
            )
        binding = _binding(config, source=source, access=MaterializedViewAccess.READ)
        expected = _recovery_contract(config, source=source, binding=binding)
        with marker.open(encoding="utf-8") as handle:
            observed = json.load(handle)
        if observed != expected:
            raise ValueError("Qwen tokenizer recovery contract does not match the source.")
        _write_bytes(target_path, source_path.read_bytes())
    observed = _manifest_contract(config.output_root, split=config.split)
    if observed != source:
        raise ValueError("published Qwen tokenizer manifest contract does not match source.")


def _validate_tokenizer_grid(
    tokenizer: SpeakerGridTokenizer,
    *,
    root: Path,
    split: str,
) -> None:
    with qwen_speaker_grid(tokenizer=tokenizer, root=root, split=split).load() as grid:
        if not grid.sealed or len(grid.cells) < 1 or len(grid) < 1:
            raise ValueError(f"Qwen TTS {tokenizer.value} grid is empty or unsealed: {root}.")
        sample = grid.cells[0]
        audio = sample.get((Role.DEFAULT, Modality.AUDIO))
        output = audio_tokenizer_binding(tokenizer.value).output
        if not isinstance(audio, AudioItem) or output not in audio.views:
            raise ValueError(
                f"Qwen TTS {tokenizer.value} grid does not expose {output.value!r}."
            )


def _summary(
    config: TokenizerConfig,
    materialization: MaterializationStatus,
    *,
    source: Mapping[str, object],
) -> dict[str, object]:
    return {
        "config": run_config(config),
        "source_manifest_digest": source["manifest_digest"],
        **materialization.to_dict(),
    }


def _validate_roots(input_root: Path, output_root: Path) -> None:
    input_resolved = input_root.expanduser().resolve()
    output_resolved = output_root.expanduser().resolve()
    if input_resolved == output_resolved:
        raise ValueError("Qwen tokenizer input_root and output_root must differ.")
    if input_resolved in output_resolved.parents or output_resolved in input_resolved.parents:
        raise ValueError("Qwen tokenizer input_root and output_root must not be nested.")


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    payload = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        indent=2,
        sort_keys=True,
    ) + "\n"
    _write_bytes(path, payload.encode("utf-8"))


def _write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{path.name}.", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        staged.write_bytes(payload)
        os.replace(staged, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("status", "produce"):
        subparser = subparsers.add_parser(command)
        _view_arguments(subparser)
        if command == "produce":
            _produce_arguments(subparser)
    args = parser.parse_args(argv)
    if getattr(args, "num_workers", 1) == 0:
        args.read_prefetch = None
    if getattr(args, "write_workers", 1) == 0:
        args.write_prefetch = None
    return args


def _view_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument(
        "--tokenizer",
        type=SpeakerGridTokenizer,
        choices=tuple(SpeakerGridTokenizer),
        required=True,
    )
    parser.add_argument("--variant", default=published_speaker_grid_variant())
    parser.add_argument("--split", default="train")


def _produce_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--max-shard-samples", type=_positive_int_arg, default=100_000)
    parser.add_argument("--batch-size", type=_positive_int_arg)
    parser.add_argument("--num-workers", type=_non_negative_int_arg, default=4)
    parser.add_argument("--read-prefetch", type=_positive_int_arg, default=2)
    parser.add_argument("--write-workers", type=_non_negative_int_arg, default=4)
    parser.add_argument("--write-prefetch", type=_positive_int_arg, default=8)


def _non_empty_string(value: str, *, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _positive_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _non_negative_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return value


def _optional_positive_int(value: int | None, *, name: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, name=name)


def _positive_int_arg(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive.")
    return parsed


def _non_negative_int_arg(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative.")
    return parsed


if __name__ == "__main__":
    main()
