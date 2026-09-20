#!/usr/bin/env python3
"""Verify the retained US Emilia cache through the workspace source entry."""

from __future__ import annotations

import json
import time
from pathlib import Path

from zhuyin.datasets.emilia import Emilia

_LEGACY_CONFIG = "default-b354dd27a00d0042"
_LEGACY_HASH = "d7f2f7340a6385696f3766c8049fa920a4707c07"


def main() -> None:
    resource = Emilia(split="train", language="en", subset="emilia")
    dataset = resource.load()
    print(
        f"LOGICAL_RESOURCE split={resource.split} language={resource.language}",
        flush=True,
    )
    print(f"SPEC {dataset.spec}", flush=True)
    _print_cache_layout(dataset)
    sample_started = time.monotonic()
    sample = dataset[0]
    print(
        f"SAMPLE_READ_OK elapsed_s={time.monotonic() - sample_started:.3f}",
        flush=True,
    )
    print(
        "SAMPLE_KEYS",
        [(key[0].value, key[1].value) for key in sample],
        flush=True,
    )
    for key, item in sample.items():
        views = {
            str(view): (
                list(value.shape),
                str(value.dtype),
            )
            if hasattr(value, "shape")
            else type(value).__name__
            for view, value in item.views.items()
        }
        print("ITEM", key, "VIEWS", views, "META", dict(item.meta), flush=True)


def _print_cache_layout(dataset: object) -> None:
    import os

    spec = dataset.spec  # type: ignore[attr-defined]
    legacy_root = Path(os.environ["HF_DATASETS_CACHE"]) / "amphion___emilia-dataset"
    source_root = (
        Path(os.environ["ANYDATASET_HOME"])
        / "cache"
        / "sources"
        / spec.id
        / "amphion__emilia-dataset"
    )
    info_path = (
        legacy_root
        / _LEGACY_CONFIG
        / "0.0.0"
        / _LEGACY_HASH
        / "dataset_info.json"
    )
    print(f"CACHE_LEGACY_ROOT {legacy_root}", flush=True)
    print(f"CACHE_SOURCE_ROOT {source_root}", flush=True)
    print(f"CACHE_SOURCE_ROOT_IS_LINK {source_root.is_symlink()}", flush=True)
    if source_root.is_symlink():
        print(f"CACHE_SOURCE_ROOT_LINK {source_root.resolve()}", flush=True)
    print(f"CACHE_INFO_EXISTS {info_path.exists()}", flush=True)
    if info_path.is_file():
        info = json.loads(info_path.read_text())
        splits = info.get("splits") or {}
        print(
            "CACHE_NUM_EXAMPLES",
            {
                name: value.get("num_examples")
                for name, value in splits.items()
                if isinstance(value, dict)
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
