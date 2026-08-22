"""Produce or inspect the offline UniST static selection index."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from typing import Any

from zhuyin.datasets._unist_filter import (
    UNIST_ASSET_REPOSITORY,
    ensure_published,
    publish,
    read_local_manifest,
    write_asset_manifest,
)
from zhuyin.datasets.unist import DEFAULT_DATASET_REVISION


def _splits(
    values: Iterable[str] | None,
    *,
    default: tuple[str, ...] = ("train", "validation", "test"),
) -> tuple[str, ...]:
    selected = tuple(values or ())
    return selected or default


def status(splits: Iterable[str], *, revision: str) -> tuple[dict[str, Any], ...]:
    """Read published manifests without opening the source dataset."""

    result: list[dict[str, Any]] = []
    for split in splits:
        try:
            manifest = read_local_manifest(split=split, revision=revision)
        except FileNotFoundError:
            result.append({"split": split, "revision": revision, "published": False})
        else:
            result.append({"published": True, **manifest.as_dict()})
    return tuple(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("status", "produce", "fetch", "upload")
    )
    parser.add_argument("--split", action="append", help="split; defaults to all UniST splits")
    parser.add_argument("--revision", default=DEFAULT_DATASET_REVISION)
    parser.add_argument("--repo-id", default=UNIST_ASSET_REPOSITORY)
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--commit-message", default="Publish UniST filter selections")
    args = parser.parse_args()
    selected = _splits(
        args.split,
        default=("train", "validation")
        if args.command in {"fetch", "upload"}
        else ("train", "validation", "test"),
    )
    if args.command == "status":
        for item in status(selected, revision=args.revision):
            print(json.dumps(item, ensure_ascii=True), flush=True)
        return
    if args.command == "fetch":
        for split in selected:
            ensure_published(split=split, revision=args.revision)
            print(json.dumps({"split": split, "fetched": True}), flush=True)
        return
    if args.command == "upload":
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:  # pragma: no cover - dependency is package metadata
            raise RuntimeError("UniST asset upload requires the 'huggingface-hub' package.") from exc
        manifest_path = write_asset_manifest(revision=args.revision, splits=selected)
        root = manifest_path.parent
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        patterns = ["manifest.json"]
        for split in selected:
            entry = payload["splits"][split]
            patterns.extend((entry["manifest"]["path"], entry["index"]["path"]))
        api = HfApi()
        api.create_repo(
            repo_id=args.repo_id,
            repo_type="dataset",
            private=args.private,
            exist_ok=True,
        )
        api.upload_folder(
            repo_id=args.repo_id,
            repo_type="dataset",
            folder_path=str(root),
            allow_patterns=patterns,
            commit_message=args.commit_message,
        )
        print(json.dumps({"uploaded": True, "repo_id": args.repo_id}), flush=True)
        return
    for split in selected:
        manifest = publish(split=split, revision=args.revision)
        print(json.dumps(manifest.as_dict(), ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
