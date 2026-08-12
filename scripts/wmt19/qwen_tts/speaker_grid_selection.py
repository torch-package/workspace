"""Publish immutable Qwen TTS grid selections from lightweight duration metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from anydataset.store.manifest.schema import SampleManifestEntry
from anydataset.types import AudioMeta

from zhuyin.datasets.wmt19 import SpeakerGridTokenizer, qwen_speaker_grid
from zhuyin.datasets.wmt19 import _qwen_tts_selection as artifact
from zhuyin.datasets.wmt19._qwen_speaker_grid import _LoadedQwenSpeakerGrid
from zhuyin.datasets.wmt19._qwen_tts_resource import speaker_grid_root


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


def select_sources_by_max_duration(
    grid: _LoadedQwenSpeakerGrid,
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
    grid: _LoadedQwenSpeakerGrid,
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
    selected = artifact.validate_source_indices(list(source_indices))
    _require_manifest_order(selected, grid.source_indices)
    source_payload = artifact.json_payload(selected)
    audit_payload = artifact.json_payload(dict(audit))
    store_identity, grid_identity = artifact.identity(root, grid, split=split)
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
                "path": artifact.SOURCE_INDICES_FILE,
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
        (temporary / artifact.SOURCE_INDICES_FILE).write_bytes(source_payload)
        (temporary / artifact.AUDIT_FILE).write_bytes(audit_payload)
        (temporary / artifact.MANIFEST_FILE).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (temporary / artifact.READY_FILE).write_text("ready\n", encoding="utf-8")
        temporary.rename(output)
    except Exception:
        if output.exists():
            _verify_existing(root, manifest, selected, dict(audit))
            return output
        raise
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return output


def publish_max_duration_selection(
    root: Path,
    grid: _LoadedQwenSpeakerGrid,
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
    tokenizer = None if args.tokenizer is None else SpeakerGridTokenizer(args.tokenizer)
    root = speaker_grid_root(
        args.root,
        tokenizer=None if tokenizer is None else tokenizer.value,
    )
    grid = qwen_speaker_grid(
        root=root,
        tokenizer=tokenizer,
        split=args.split,
    ).filter(None).load()
    output, selection = publish_max_duration_selection(
        root,
        grid,
        revision=args.revision,
        split=args.split,
        max_duration_seconds=args.max_duration_seconds,
    )
    print(
        json.dumps(
            {
                "artifact": str(output),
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
        "--tokenizer",
        choices=tuple(tokenizer.value for tokenizer in SpeakerGridTokenizer),
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--max-duration-seconds", type=float, required=True)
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
    source_indices: tuple[int, ...],
    audit: dict[str, Any],
) -> None:
    actual, actual_indices, actual_audit = artifact.read(
        root,
        revision=expected["revision"],
        split=expected["split"],
    )
    if actual != expected or actual_indices != source_indices or actual_audit != audit:
        output = artifact.selection_dir(root, expected["revision"], expected["split"])
        raise FileExistsError(
            f"Qwen TTS grid selection revision already exists with different content: {output}"
        )


if __name__ == "__main__":
    main()
