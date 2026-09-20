"""Explicit store permission repair and paired-feature index recovery.

Resource selectors resolve logical roots; callers may override a standard store
with --root. Permission repair preserves lock inodes and skips symlinks. Pair
recovery takes both producer locks and retains all immutable payload shards.
Nothing runs against real stores merely by importing this module.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path

from anytrain.audio.codec.shards import ShardWriter, atomic_json, read_index

from scripts._argparse import non_negative_int
from scripts._audio_tokenizers import reconstruction_binding, tokenizer_view_binding
from scripts._io import write_json
from zhuyin.datasets.covost2 import CoVoST2
from zhuyin.datasets.emilia import Emilia
from zhuyin.datasets.unist import UniST
from zhuyin.tokenizers.pre_vq_pair import committed_prefix


def recover_pair(root: Path) -> dict[str, object]:
    """Recover only unpublished index tails while holding both writer locks."""
    root = root.expanduser().resolve()
    for store in (root, root / "layers"):
        if not (store / "index.jsonl").is_file():
            raise FileNotFoundError(f"paired store index is missing: {store}")
    try:
        with (
            ShardWriter(root, blocking=False) as targets,
            ShardWriter(
                root / "layers",
                blocking=False,
            ) as layers,
        ):
            count = committed_prefix(root)
            rows = read_index(root / "index.jsonl")
            layer_rows = read_index(root / "layers" / "index.jsonl")
            if count > min(len(rows), len(layer_rows)):
                raise ValueError("pair watermark exceeds committed store coverage")
            checked_shards: set[tuple[Path, str]] = set()
            for index in range(count):
                for field in ("source_index", "sample_id", "semantic_length"):
                    if rows[index].get(field) != layer_rows[index].get(field):
                        raise ValueError(f"pair indexes disagree at {index}: {field}")
                for store, row in ((root, rows[index]), (root / "layers", layer_rows[index])):
                    shard = row.get("shard")
                    if not isinstance(shard, str):
                        raise ValueError(f"missing shard reference at {index}")
                    if (store, shard) in checked_shards:
                        continue
                    checked_shards.add((store, shard))
                    path = (store / shard).resolve()
                    if not path.is_relative_to(store) or not path.is_file():
                        raise ValueError(f"invalid or missing shard reference: {shard}")
            before = (targets.completed_samples, layers.completed_samples)
            atomic_json(
                root / "paired-prefix.json",
                {
                    "schema": "zhuyin-pre-vq-pair-v1",
                    "completed_samples": count,
                },
            )
            targets.truncate(count)
            layers.truncate(count)
            return {"root": str(root), "before": before, "completed_samples": count}
    except BlockingIOError as error:
        raise RuntimeError(
            f"store has an active writer; stop it before recovery: {root}"
        ) from error


def repair_permissions(
    root: Path,
    *,
    file_mode: int = 0o664,
    directory_mode: int = 0o775,
    uid: int | None = None,
    gid: int | None = None,
) -> int:
    """Repair modes without unlinking locks, following links or removing data."""
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"permission root is missing: {root}")
    changed = 0
    for path in _paths(root):
        if path.is_symlink():
            continue
        if not path.is_file() and not path.is_dir():
            continue
        if uid is not None or gid is not None:
            os.chown(
                path, -1 if uid is None else uid, -1 if gid is None else gid, follow_symlinks=False
            )
        os.chmod(path, directory_mode if path.is_dir() else file_mode, follow_symlinks=False)
        changed += 1
    return changed


def _paths(root: Path) -> Iterator[Path]:
    yield root
    for kind in ("access-read", "access-write", "materialize"):
        lock = root.parent / f".{root.name}.{kind}.lock"
        if lock.is_file():
            yield lock
    for directory, children, files in os.walk(root, followlinks=False):
        parent = Path(directory)
        for name in children + files:
            yield parent / name


def _roots(args: argparse.Namespace) -> tuple[Path, ...]:
    if args.root is not None:
        return (args.root,) if args.staging_dir is None else (args.root, args.staging_dir)
    if args.resource == "emilia-pre-vq":
        return (Emilia(language=args.language, split=args.split).pre_vq().output_dir,)
    if args.resource == "emilia-tokenized":
        view = Emilia(language=args.language, split=args.split).tokenize(args.tokenizer)
    elif args.resource == "covost2-tokenized":
        view = CoVoST2(
            split=args.split,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
        ).tokenize(args.tokenizer)
    else:
        resource = UniST(split=args.split).decode_bicodec()
        if args.tokenizer == "waveform":
            binding = reconstruction_binding(resource)
            roots = [Path(binding.output_dir)]
            if binding.staging_dir is not None:
                staging = Path(binding.staging_dir)
                if args.command != "permissions" or staging.is_dir():
                    roots.append(staging)
            return tuple(roots)
        view = resource.tokenize(args.tokenizer)
    binding = tokenizer_view_binding(view)
    roots = [Path(binding.output_dir)]
    if binding.staging_dir is not None:
        staging = Path(binding.staging_dir)
        if args.command != "permissions" or staging.is_dir():
            roots.append(staging)
    return tuple(roots)


@contextmanager
def quiescent(output: Path, staging: Path) -> Iterator[None]:
    """Hold the existing AnyDataset writer gates without replacing lock files."""
    output, staging = output.resolve(), staging.resolve()
    if output == staging or output.is_relative_to(staging) or staging.is_relative_to(output):
        raise ValueError("canonical and staging roots must be separate trees")
    locks = (
        output.parent / f".{output.name}.access-write.lock",
        output / ".producer.lock",
        output.parent / f".{output.name}.materialize.lock",
        staging / ".producer.lock",
    )
    with ExitStack() as stack:
        for path in locks:
            stream = stack.enter_context(path.open("a+b"))
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(
                    f"active writer owns {path}; stop it before maintenance"
                ) from error
        yield


def repair_resume(output: Path, staging: Path) -> dict[str, object]:
    """Update only the historical permissions field while producers are stopped."""
    with quiescent(output, staging):
        path = staging / "resume.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        materializer = value.get("materializer")
        if not isinstance(materializer, dict):
            raise ValueError("resume.json must contain a materializer mapping")
        old = materializer.get("permissions")
        materializer["permissions"] = {"file": 0o664, "directory": 0o775}
        write_json(path, value)
    return {"resume": str(path), "previous_permissions": old}


def quarantine_staging(output: Path, staging: Path) -> Path:
    """Move quiescent staging aside only after the canonical catalog is sealed."""
    if staging.is_symlink():
        raise ValueError("staging quarantine requires a concrete directory, not a symlink")
    with quiescent(output, staging):
        catalog = json.loads((output / "catalog.json").read_text(encoding="utf-8"))
        if catalog.get("sealed") is not True:
            raise ValueError("staging quarantine requires a sealed canonical catalog")
        destination = staging.with_name(f"{staging.name}.quarantine-{time.time_ns()}")
        staging.rename(destination)
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("permissions", "recover-pre-vq", "resume-permissions", "quarantine-staging"),
    )
    parser.add_argument(
        "--resource",
        choices=("emilia-pre-vq", "emilia-tokenized", "covost2-tokenized", "unist-reconstructed"),
        default="emilia-pre-vq",
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--staging-dir", type=Path)
    parser.add_argument("--language", nargs="+", default=["en"])
    parser.add_argument("--split", default="train")
    parser.add_argument("--tokenizer", nargs="+", default=["glm4"])
    parser.add_argument("--source-lang", default="zh")
    parser.add_argument("--target-lang", default="en")
    parser.add_argument("--uid", type=non_negative_int)
    parser.add_argument("--gid", type=non_negative_int)
    args = parser.parse_args(argv)
    if args.command == "recover-pre-vq" and args.resource != "emilia-pre-vq":
        parser.error("recover-pre-vq requires an Emilia pre-VQ pair")
    if args.root is not None and (len(args.language) != 1 or len(args.tokenizer) != 1):
        parser.error("explicit --root selects one store")
    for language in args.language:
        for tokenizer in args.tokenizer:
            selected = argparse.Namespace(
                **{**vars(args), "language": language, "tokenizer": tokenizer}
            )
            roots = _roots(selected)
            if args.command in {"resume-permissions", "quarantine-staging"}:
                if len(roots) != 2:
                    parser.error("this operation requires canonical and staging roots")
                output, staging = roots
                if args.command == "resume-permissions":
                    print(json.dumps(repair_resume(output, staging)), flush=True)
                else:
                    print(
                        json.dumps({"quarantine": str(quarantine_staging(output, staging))}),
                        flush=True,
                    )
                    continue
            for root in roots:
                if args.command == "recover-pre-vq":
                    report = recover_pair(root)
                else:
                    report = {
                        "root": str(root),
                        "changed": repair_permissions(root, uid=args.uid, gid=args.gid),
                    }
                print(json.dumps(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
