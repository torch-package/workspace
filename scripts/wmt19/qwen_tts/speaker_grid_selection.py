"""Publish immutable Qwen TTS grid selections from lightweight duration metadata."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from anydataset.store.manifest.schema import SampleManifestEntry
from anydataset.types import AudioMeta

from scripts._argparse import positive_float
from scripts.wmt19.qwen_tts._resource import selection_artifact as artifact
from scripts.wmt19.qwen_tts._resource import speaker_grid_root
from zhuyin.datasets.wmt19 import (
    LoadedQwenSpeakerGrid,
    SpeakerGridTokenizer,
    qwen_speaker_grid,
)


@dataclass(frozen=True)
class DurationAnomaly:
    """One flat cell whose stored duration exceeds the configured threshold."""

    flat_index: int
    source_index: int
    role: str
    speaker_id: str
    duration_seconds: float


@dataclass(frozen=True)
class DurationSelection:
    """Source-level aggregation of a flat-cell duration audit."""

    max_duration_seconds: float
    source_indices: tuple[int, ...]
    rejected_source_indices: tuple[int, ...]
    total_source_count: int
    total_cell_count: int
    max_observed_duration_seconds: float
    anomalies: tuple[DurationAnomaly, ...]

    def policy(self) -> dict[str, Any]:
        return {
            "name": "max_duration_seconds",
            "max_duration_seconds": self.max_duration_seconds,
            "source_aggregation": "reject_if_any_required_cell_exceeds",
        }

    def audit(self) -> dict[str, Any]:
        return {
            "counts": {
                "total_sources": self.total_source_count,
                "selected_sources": len(self.source_indices),
                "rejected_sources": len(self.rejected_source_indices),
                "total_cells": self.total_cell_count,
                "anomalous_cells": len(self.anomalies),
            },
            "max_observed_duration_seconds": self.max_observed_duration_seconds,
            "rejected_source_indices": list(self.rejected_source_indices),
            "anomalous_cells": [asdict(value) for value in self.anomalies],
        }


class _PublishConflict(Exception):
    """A competing publisher created the destination before our rename."""


def select_sources_by_max_duration(
    grid: LoadedQwenSpeakerGrid,
    *,
    max_duration_seconds: float,
) -> DurationSelection:
    """Reject a source when any required grid cell exceeds the duration limit.

    The scan only calls ``cost_row`` and reads ``AudioMeta.DURATION`` from the
    sample manifest; waveform or tokenizer payloads are never materialized.
    """

    threshold = _positive_finite(max_duration_seconds, name="max_duration_seconds")
    cost_row = getattr(grid.cells, "cost_row", None)
    if not callable(cost_row):
        raise TypeError("Qwen TTS grid cells must expose cost_row(index).")
    speaker_count = len(grid.speaker_ids)
    expected_cells = len(grid.row_specs) * speaker_count
    if len(grid.cells) != expected_cells:
        raise ValueError("Qwen TTS grid cell count does not match row and speaker axes.")

    rejected: set[int] = set()
    anomalies: list[DurationAnomaly] = []
    max_observed = 0.0
    for flat_index in range(expected_cells):
        row = cost_row(flat_index)
        duration = _duration_seconds(row, grid.audio_ref, flat_index=flat_index)
        max_observed = max(max_observed, duration)
        if duration <= threshold:
            continue
        row_index, speaker_index = divmod(flat_index, speaker_count)
        row_spec = grid.row_specs[row_index]
        rejected.add(row_spec.source_index)
        anomalies.append(
            DurationAnomaly(
                flat_index=flat_index,
                source_index=row_spec.source_index,
                role=row_spec.role.value,
                speaker_id=grid.speaker_ids[speaker_index],
                duration_seconds=duration,
            )
        )

    source_indices = tuple(
        source_index
        for source_index in grid.source_indices
        if source_index not in rejected
    )
    rejected_source_indices = tuple(
        source_index for source_index in grid.source_indices if source_index in rejected
    )
    return DurationSelection(
        max_duration_seconds=threshold,
        source_indices=source_indices,
        rejected_source_indices=rejected_source_indices,
        total_source_count=len(grid.source_indices),
        total_cell_count=expected_cells,
        max_observed_duration_seconds=max_observed,
        anomalies=tuple(anomalies),
    )


def publish(
    root: Path,
    grid: LoadedQwenSpeakerGrid,
    *,
    revision: str,
    split: str,
    source_indices: Sequence[int],
    policy: Mapping[str, Any],
    audit: Mapping[str, Any],
) -> Path:
    """Publish one complete source selection or verify identical existing content."""

    root = Path(root)
    revision = artifact.segment("revision", revision)
    split = artifact.segment("split", split)
    selected_indices = artifact.validate_source_indices(list(source_indices))
    _require_manifest_order(selected_indices, grid.source_indices)
    store_identity, grid_identity, sources = artifact.identity(root, grid, split=split)
    artifact.validate_waveform_store(store_identity)
    by_index = {source["source_index"]: source for source in sources}
    selected = tuple(by_index[source_index] for source_index in selected_indices)
    source_payload = artifact.json_payload(selected)
    audit_payload = artifact.json_payload(dict(audit))
    manifest = artifact.validate_manifest(
        {
            "schema_version": artifact.SCHEMA_VERSION,
            "dataset": "qwen_tts_speaker_grid",
            "revision": revision,
            "split": split,
            "store": store_identity,
            "grid": grid_identity,
            "policy": dict(policy),
            "selection": {
                "path": artifact.SOURCES_FILE,
                "count": len(selected),
                "sha256": hashlib.sha256(source_payload).hexdigest(),
            },
            "audit": {
                "path": artifact.AUDIT_FILE,
                "sha256": hashlib.sha256(audit_payload).hexdigest(),
            },
        }
    )
    output = artifact.selection_dir(root, revision, split)
    if output.exists():
        _verify_existing(root, manifest, selected, dict(audit))
        return output

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{split}-", dir=output.parent))
    try:
        _write_bytes(temporary / artifact.SOURCES_FILE, source_payload)
        _write_bytes(temporary / artifact.AUDIT_FILE, audit_payload)
        _write_bytes(
            temporary / artifact.MANIFEST_FILE,
            (
                json.dumps(
                    manifest,
                    allow_nan=False,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8"),
        )
        _write_bytes(temporary / artifact.READY_FILE, b"ready\n")
        _publish_directory(temporary, output)
    except _PublishConflict:
        _verify_existing(root, manifest, selected, dict(audit))
        return output
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return output


def attach(
    source_root: Path,
    target_root: Path,
    target_grid: LoadedQwenSpeakerGrid,
    *,
    revision: str,
    split: str,
) -> Path:
    """Atomically copy one canonical selection to a direct tokenizer child."""

    source_root = Path(source_root)
    target_root = Path(target_root)
    manifest, sources, audit = artifact.read(
        source_root,
        revision=revision,
        split=split,
    )
    target_store, target_identity, _target_sources = artifact.identity(
        target_root,
        target_grid,
        split=split,
    )
    artifact.validate_target(manifest, target_store, target_identity)
    if not artifact.is_direct_child(manifest, target_store):
        raise ValueError(
            "Qwen TTS grid selection attachment target must be a direct tokenizer child."
        )
    output = artifact.selection_dir(target_root, revision, split)
    if output.exists():
        _verify_attached(output, manifest, sources, audit)
        return output

    source = artifact.selection_dir(source_root, revision, split)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{split}-", dir=output.parent))
    try:
        for name in (
            artifact.SOURCES_FILE,
            artifact.AUDIT_FILE,
            artifact.MANIFEST_FILE,
            artifact.READY_FILE,
        ):
            _write_bytes(temporary / name, (source / name).read_bytes())
        _verify_attached(temporary, manifest, sources, audit)
        _publish_directory(temporary, output)
    except _PublishConflict:
        _verify_attached(output, manifest, sources, audit)
        return output
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return output


def publish_max_duration_selection(
    root: Path,
    grid: LoadedQwenSpeakerGrid,
    *,
    revision: str,
    split: str,
    max_duration_seconds: float,
) -> tuple[Path, DurationSelection]:
    """Audit one grid with cost rows and publish its source-level selection."""

    selection = select_sources_by_max_duration(
        grid,
        max_duration_seconds=max_duration_seconds,
    )
    output = publish(
        root,
        grid,
        revision=revision,
        split=split,
        source_indices=selection.source_indices,
        policy=selection.policy(),
        audit=selection.audit(),
    )
    return output, selection


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    root = speaker_grid_root(args.root)
    with qwen_speaker_grid(root=root, split=args.split).filter(None).load() as grid:
        output, selection = publish_max_duration_selection(
            root,
            grid,
            revision=args.revision,
            split=args.split,
            max_duration_seconds=args.max_duration_seconds,
        )
    attached: list[str] = []
    for name, target in args.attach_to:
        try:
            tokenizer = SpeakerGridTokenizer(name)
        except ValueError as error:
            expected = ", ".join(value.value for value in SpeakerGridTokenizer)
            raise ValueError(
                f"unsupported Qwen TTS tokenizer attachment {name!r}; expected: {expected}."
            ) from error
        target_root = speaker_grid_root(target, tokenizer=name)
        with qwen_speaker_grid(
            root=target_root,
            tokenizer=tokenizer,
            split=args.split,
        ).load() as target_grid:
            attached.append(
                str(
                    attach(
                        root,
                        target_root,
                        target_grid,
                        revision=args.revision,
                        split=args.split,
                    )
                )
            )
    print(
        json.dumps(
            {
                "artifact": str(output),
                "attached": attached,
                "policy": selection.policy(),
                **selection.audit(),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument(
        "--attach-to",
        action="append",
        default=[],
        nargs=2,
        metavar=("TOKENIZER", "ROOT"),
        type=str,
        help="atomically attach the canonical artifact to one direct tokenizer child",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--max-duration-seconds", type=positive_float, required=True)
    return parser.parse_args(argv)


def _duration_seconds(
    value: object,
    audio_ref: tuple[object, object],
    *,
    flat_index: int,
) -> float:
    if not isinstance(value, SampleManifestEntry):
        raise TypeError(
            f"Qwen TTS grid cost_row({flat_index}) must return SampleManifestEntry."
        )
    entry = value.item(cast(Any, audio_ref))
    if entry is None:
        raise ValueError(f"Qwen TTS grid cell {flat_index} is missing audio metadata.")
    raw = entry[1].get(AudioMeta.DURATION.value)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(
            f"Qwen TTS grid cell {flat_index} AudioMeta.DURATION must be numeric."
        )
    duration = float(raw)
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError(
            f"Qwen TTS grid cell {flat_index} AudioMeta.DURATION must be finite and non-negative."
        )
    return duration


def _positive_finite(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric.")
    resolved = float(value)
    if not math.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return resolved


def _require_manifest_order(
    selected: tuple[int, ...],
    available: tuple[int, ...],
) -> None:
    positions = {source_index: index for index, source_index in enumerate(available)}
    previous = -1
    for source_index in selected:
        try:
            position = positions[source_index]
        except KeyError as error:
            raise ValueError(
                f"Qwen TTS grid selection contains unknown source index {source_index}."
            ) from error
        if position <= previous:
            raise ValueError(
                "Qwen TTS grid selection source indices must follow manifest order."
            )
        previous = position


def _verify_existing(
    root: Path,
    expected: artifact.SelectionManifest,
    sources: tuple[artifact.SourceIdentity, ...],
    audit: dict[str, Any],
) -> None:
    actual, actual_indices, actual_audit = artifact.read(
        root,
        revision=expected["revision"],
        split=expected["split"],
    )
    if actual != expected or actual_indices != sources or actual_audit != audit:
        output = artifact.selection_dir(root, expected["revision"], expected["split"])
        raise FileExistsError(
            f"Qwen TTS grid selection revision already exists with different content: {output}"
        )


def _verify_attached(
    directory: Path,
    expected: artifact.SelectionManifest,
    sources: tuple[artifact.SourceIdentity, ...],
    audit: dict[str, Any],
) -> None:
    ready = directory / artifact.READY_FILE
    if not ready.is_file():
        raise FileExistsError(
            f"Qwen TTS grid selection attachment exists but is not published: {directory}"
        )
    actual = artifact.validate_manifest(
        json.loads((directory / artifact.MANIFEST_FILE).read_text(encoding="utf-8"))
    )
    selected_payload = (directory / artifact.SOURCES_FILE).read_bytes()
    selected = artifact.validate_sources(json.loads(selected_payload))
    audit_payload = (directory / artifact.AUDIT_FILE).read_bytes()
    actual_audit = json.loads(audit_payload)
    valid = (
        actual == expected
        and selected == sources
        and actual_audit == audit
        and hashlib.sha256(selected_payload).hexdigest()
        == expected["selection"]["sha256"]
        and hashlib.sha256(audit_payload).hexdigest() == expected["audit"]["sha256"]
    )
    if not valid:
        raise FileExistsError(
            f"Qwen TTS grid selection attachment already exists with different content: "
            f"{directory}"
        )


def _write_bytes(path: Path, payload: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _publish_directory(staged: Path, output: Path) -> None:
    _fsync_directory(staged)
    try:
        staged.rename(output)
    except OSError as error:
        if error.errno in {errno.EEXIST, errno.ENOTEMPTY} and output.exists():
            raise _PublishConflict from error
        raise
    _fsync_directory(output.parent)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


if __name__ == "__main__":
    main()
