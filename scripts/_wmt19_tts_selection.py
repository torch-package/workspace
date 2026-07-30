"""Publish immutable WMT19 TTS selections for one physical store view."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from anydataset.store.reader import read_store_manifest

from zhuyin.datasets._wmt19_tts_selection import (
    INDICES_FILE,
    MANIFEST_FILE,
    READY_FILE,
    SCHEMA_VERSION,
    SelectionManifest,
    read,
    selection_dir,
    snapshot,
    validate_manifest,
)


def publish(
    root: Path,
    *,
    store_dir: str,
    revision: str,
    split: str,
    indices: Sequence[int],
    policy: Mapping[str, Any],
) -> Path:
    """Publish one complete selection revision or verify identical content."""

    root = Path(root)
    store_root = root / store_dir
    store = read_store_manifest(store_root)
    if store.split != split:
        raise ValueError(
            f"WMT19 store {store_dir!r} split {store.split!r} does not match {split!r}."
        )
    selected = _indices(indices, sample_count=store.sample_count)
    payload = (
        json.dumps(selected, ensure_ascii=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    manifest = validate_manifest(
        {
            "schema_version": SCHEMA_VERSION,
            "dataset": "wmt19_tts",
            "store_dir": store_dir,
            "revision": revision,
            "split": split,
            "store": {
                "snapshot": snapshot(store_root),
                "dataset_id": store.dataset_id,
                "sample_count": store.sample_count,
                "provenance": dict(store.provenance),
            },
            "policy": dict(policy),
            "selection": {
                "path": INDICES_FILE,
                "count": len(selected),
                "sha256": hashlib.sha256(payload).hexdigest(),
            },
        }
    )
    output = selection_dir(root, store_dir, revision, split)
    if output.exists():
        _verify_existing(root, manifest, selected)
        return output

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{split}-", dir=output.parent))
    try:
        (temporary / INDICES_FILE).write_bytes(payload)
        (temporary / MANIFEST_FILE).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (temporary / READY_FILE).write_text("ready\n", encoding="utf-8")
        temporary.rename(output)
    except Exception:
        if output.exists():
            try:
                _verify_existing(root, manifest, selected)
                return output
            except Exception:
                pass
        raise
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return output


def rule_version(revision: str, config: Mapping[str, Any]) -> str:
    """Bind a declared rule revision to its complete semantic configuration."""

    if not isinstance(revision, str) or not revision:
        raise ValueError("rule revision must be a non-empty string.")
    payload = json.dumps(
        dict(config),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{revision}-{hashlib.sha256(payload).hexdigest()[:16]}"


def _verify_existing(
    root: Path,
    expected: SelectionManifest,
    indices: tuple[int, ...],
) -> None:
    actual, actual_indices = read(
        root,
        store_dir=expected["store_dir"],
        revision=expected["revision"],
        split=expected["split"],
    )
    if actual != expected or actual_indices != indices:
        path = selection_dir(
            root,
            expected["store_dir"],
            expected["revision"],
            expected["split"],
        )
        raise FileExistsError(
            f"WMT19 selection revision already exists with different content: {path}"
        )


def _indices(values: Sequence[int], *, sample_count: int) -> tuple[int, ...]:
    output = []
    previous = -1
    for position, value in enumerate(values):
        if type(value) is not int:
            raise TypeError(f"selection index {position} must be an integer.")
        if value <= previous:
            raise ValueError("selection indices must be strictly increasing.")
        if value >= sample_count:
            raise ValueError("selection index exceeds the store sample count.")
        output.append(value)
        previous = value
    return cast(tuple[int, ...], tuple(output))


__all__ = ["publish", "rule_version"]
