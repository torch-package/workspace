"""Rebuild one corrupted Emilia GLM4 EN segment on a side root, then swap it in.

Targets the known bad range ``[5644291, 5648387)`` (catalog segment
``00001693-000005644291-000005648387``). Writes into an isolated output root so
the live EN producer lock is not contested. After commit, verifies parquet/tar
coverage and rejects float32 ``[1, 1]`` placeholder audio (the truncated tail),
then optionally atomically replaces the live segment directory.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts._audio_tokenizers import tokenizer_view_binding
from zhuyin.env import asset_root

# Catalog entry for the only known 0-byte parquet damage in glm4 EN.
_SAMPLE_START = 5_644_291
_SAMPLE_STOP = 5_648_387
_SEGMENT_NAME = "00001693-000005644291-000005648387"


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    started = time.monotonic()
    sample_start = args.sample_start
    sample_stop = args.sample_stop
    if sample_stop <= sample_start:
        raise ValueError("sample_stop must be greater than sample_start")
    count = sample_stop - sample_start
    indexes = range(sample_start, sample_stop)

    live_root = (
        args.live_root
        if args.live_root is not None
        else asset_root("emilia/tokenized") / "glm4" / "en" / "train"
    )
    side_root = (
        args.side_root
        if args.side_root is not None
        else asset_root("emilia/tokenized") / "glm4" / "en" / "_repair_1693"
    )
    rebuilt = side_root / "rebuilt-segment"
    live_segment = live_root / "segments" / args.segment_name

    _log(
        "args",
        started,
        sample_start=sample_start,
        sample_stop=sample_stop,
        count=count,
        side_root=str(side_root),
        rebuilt=str(rebuilt),
        live_segment=str(live_segment),
        replace=args.replace,
    )

    if live_segment.exists():
        _log("live_segment_before", started, **_segment_sizes(live_segment))

    if args.swap_only:
        if not rebuilt.is_dir():
            raise FileNotFoundError(
                f"--swap-only requires an existing rebuilt segment at {rebuilt}"
            )
        sizes = _segment_sizes(rebuilt)
        audit = _validate_rebuilt(rebuilt, expected_samples=count)
        _log("verify_ok", started, swap_only=True, **audit)
    else:
        # Heavy imports only needed for rematerialize; keep --swap-only free of
        # glm4/datasets/torchcodec stack requirements.
        from dataclasses import replace

        from anydataset import Lang
        from anydataset.store import MaterializedViewAccess, ViewMaterializationOptions
        from anydataset.store.materialize.resume import materializer_fragments_dir
        from anydataset.store.part.commit import commit_store_fragments

        from zhuyin._model_factories import audio_tokenizer_factory
        from zhuyin.datasets.emilia import Emilia

        resource = Emilia(split=args.split, language=Lang.EN, subset="emilia")
        view = resource.tokenize("glm4", root=side_root)
        binding = replace(
            tokenizer_view_binding(view),
            access=MaterializedViewAccess.WRITE,
            provider_factory=audio_tokenizer_factory("glm4"),
        )
        options = ViewMaterializationOptions(
            max_shard_samples=args.max_shard_samples,
            batch_size=args.batch_size,
            max_batch_memory=args.max_batch_memory,
            fragment_samples=args.commit_samples,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            write_workers=args.write_workers,
            write_prefetch=args.write_prefetch,
            payload_integrity_level=args.payload_integrity_level,
        )
        _log(
            "write_start",
            started,
            output_dir=str(binding.output_dir),
            staging_dir=str(binding.staging_dir) if binding.staging_dir else None,
        )
        status = binding.write(
            options,
            devices=args.device,
            sample_indexes=indexes,
            finalize=False,
        )
        to_dict = getattr(status, "to_dict", None)
        _log(
            "write_done",
            started,
            status=to_dict() if callable(to_dict) else str(status),
        )

        fragments_dir = materializer_fragments_dir(
            binding.output_dir,
            staging_dir=binding.staging_dir,
        )
        if rebuilt.exists():
            shutil.rmtree(rebuilt)
        _log("commit_start", started, fragments_dir=str(fragments_dir))
        commit_store_fragments(
            rebuilt,
            fragments_dir,
            dataset_id=binding.dataset_id or "emilia-en-train",
            split=args.split,
            expected_sample_count=count,
            sample_start=sample_start,
            max_shard_samples=args.max_shard_samples,
            payload_integrity_level=args.payload_integrity_level,
        )
        sizes = _segment_sizes(rebuilt)
        _log("commit_done", started, **sizes)
        audit = _validate_rebuilt(rebuilt, expected_samples=count)
        _log("verify_ok", started, **audit)

    result = {
        "rebuilt": str(rebuilt),
        "live_segment": str(live_segment),
        "sample_start": sample_start,
        "sample_stop": sample_stop,
        "replaced": False,
        "verify": audit,
        **sizes,
    }
    if args.replace:
        if not live_segment.exists():
            raise FileNotFoundError(f"live segment missing: {live_segment}")
        backup = live_segment.with_name(
            f"{live_segment.name}.corrupt.bak-{time.strftime('%Y%m%d%H%M%S')}"
        )
        staging_swap = live_segment.with_name(f"{live_segment.name}.new")
        if staging_swap.exists():
            shutil.rmtree(staging_swap)
        _log("replace_start", started, backup=str(backup))
        shutil.copytree(rebuilt, staging_swap, symlinks=True)
        live_segment.rename(backup)
        staging_swap.rename(live_segment)
        _chown_tree(live_segment, uid=1030, gid=1030)
        _fix_live_store_permissions(live_root, uid=1030, gid=1030)
        # Re-check the live path after the swap so a bad rename cannot slip through.
        live_audit = _validate_rebuilt(live_segment, expected_samples=count)
        result["replaced"] = True
        result["backup"] = str(backup)
        result["live_after"] = _segment_sizes(live_segment)
        result["live_verify"] = live_audit
        _log("replace_done", started, backup=str(backup), **live_audit)

    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


def _validate_rebuilt(root: Path, *, expected_samples: int) -> dict[str, object]:
    """Fail if parquet/tar coverage is wrong or trailing audio looks like placeholders."""

    import io

    import pyarrow.parquet as pq
    import torch

    samples = root / "samples.parquet"
    if not samples.is_file() or samples.stat().st_size <= 0:
        raise RuntimeError(f"rebuilt samples.parquet missing or empty: {samples}")
    table = pq.read_table(samples)
    if table.num_rows != expected_samples:
        raise RuntimeError(
            f"rebuilt samples.parquet rows={table.num_rows}, expected {expected_samples}"
        )

    audio_manifest = root / "default/audio/glm4/manifest.parquet"
    text_manifest = root / "default/text/text/manifest.parquet"
    for path in (audio_manifest, text_manifest):
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"rebuilt manifest missing or empty: {path}")
        rows = pq.read_table(path).num_rows
        if rows != expected_samples:
            raise RuntimeError(f"{path} rows={rows}, expected {expected_samples}")

    audio_tar = root / "default/audio/glm4/shards/part-00000-000000.tar"
    text_tar = root / "default/text/text/shards/part-00000-000000.tar"
    audio_n = _tar_file_count(audio_tar)
    text_n = _tar_file_count(text_tar)
    if audio_n != expected_samples:
        raise RuntimeError(f"audio tar members={audio_n}, expected {expected_samples}")
    if text_n != expected_samples:
        raise RuntimeError(f"text tar members={text_n}, expected {expected_samples}")

    audio_rows = _manifest_rows(audio_manifest)
    # Spot-check head/mid/tail plus the historically truncated last 7 locals.
    check_locals = sorted(
        {
            0,
            expected_samples // 2,
            *range(max(0, expected_samples - 7), expected_samples),
        }
    )
    want = {_row_key(audio_rows[i]) for i in check_locals}
    blobs = _extract_tar_members(audio_tar, want)
    placeholders: list[int] = []
    shapes: dict[str, object] = {}
    for local in check_locals:
        key = _row_key(audio_rows[local])
        blob = blobs.get(key)
        if blob is None:
            raise RuntimeError(f"audio payload missing from tar: local={local} key={key}")
        obj = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
        if not torch.is_tensor(obj):
            raise RuntimeError(f"audio payload is not a tensor: local={local} key={key}")
        shape = list(obj.shape)
        shapes[str(local)] = {"shape": shape, "dtype": str(obj.dtype), "bytes": len(blob)}
        if _is_placeholder_audio(obj):
            placeholders.append(local)
    if placeholders:
        raise RuntimeError(
            "rebuilt audio still contains placeholder tensors at local indexes "
            f"{placeholders}; refusing replace"
        )

    return {
        "samples_rows": table.num_rows,
        "audio_tar_members": audio_n,
        "text_tar_members": text_n,
        "checked_locals": check_locals,
        "audio_shapes": shapes,
        "placeholder_locals": placeholders,
    }


def _is_placeholder_audio(obj: object) -> bool:
    import torch

    if not torch.is_tensor(obj):
        return True
    # Truncation fill used float32 [1, 1] all-zeros; real GLM4 codes are int64 [T, 1].
    return (
        list(obj.shape) == [1, 1]
        and str(obj.dtype) == "torch.float32"
        and bool((obj == 0).all().item())
    )


def _manifest_rows(path: Path) -> list[dict[str, object]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path).to_pydict()
    rows = [
        {key: table[key][index] for key in table} for index in range(len(table["sample_index"]))
    ]
    rows.sort(key=lambda row: int(row["sample_index"]))  # type: ignore[arg-type]
    return rows


def _tar_file_count(path: Path) -> int:
    import tarfile

    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"tar missing or empty: {path}")
    count = 0
    with tarfile.open(path, "r|") as archive:
        for member in archive:
            if member.isfile():
                count += 1
    return count


def _row_key(row: Mapping[str, Any]) -> str:
    """Return the tar member key recorded for one segment audio row."""

    key = row.get("key")
    if not isinstance(key, str) or not key:
        raise RuntimeError("segment audio row has no key.")
    return key


def _extract_tar_members(path: Path, keys: set[str]) -> dict[str, bytes]:
    import tarfile

    got: dict[str, bytes] = {}
    with tarfile.open(path, "r|") as archive:
        for member in archive:
            if not member.isfile() or member.name not in keys:
                continue
            handle = archive.extractfile(member)
            got[member.name] = b"" if handle is None else handle.read()
            if len(got) == len(keys):
                break
    return got


def _segment_sizes(root: Path) -> dict[str, object]:
    out: dict[str, object] = {"root": str(root), "exists": root.exists()}
    if not root.exists():
        return out
    for rel in (
        "samples.parquet",
        "payload-groups.json",
        "default/audio/glm4/manifest.parquet",
        "default/text/text/manifest.parquet",
    ):
        path = root / rel
        out[rel] = path.stat().st_size if path.is_file() else None
    tars = sorted(root.rglob("*.tar"))
    out["tars"] = {str(p.relative_to(root)): p.stat().st_size for p in tars}
    return out


def _chown_tree(root: Path, *, uid: int, gid: int) -> None:
    # Path.chown is 3.13+; task image is 3.12.
    try:
        for path in [root, *root.rglob("*")]:
            try:
                os.chown(path, uid, gid)
                if path.is_dir():
                    os.chmod(path, 0o775)
                elif path.is_file():
                    os.chmod(path, 0o664)
            except (PermissionError, OSError):
                pass
    except OSError:
        pass


def _fix_live_store_permissions(live_root: Path, *, uid: int, gid: int) -> None:
    """Make catalog/locks readable by uid 1030 after a root-owned repair."""

    for path in (
        live_root / "catalog.json",
        live_root / ".producer.lock",
        live_root.parent / ".producer.lock",
    ):
        if not path.exists():
            continue
        try:
            os.chown(path, uid, gid)
            if path.is_file():
                os.chmod(path, 0o664)
        except (PermissionError, OSError):
            pass


def _log(stage: str, started: float, **fields: object) -> None:
    payload = {"stage": stage, "elapsed_s": round(time.monotonic() - started, 3), **fields}
    print(
        f"EMILIA_REPAIR_SEGMENT {json.dumps(payload, ensure_ascii=False, default=str)}",
        flush=True,
    )


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train")
    parser.add_argument("--sample-start", type=int, default=_SAMPLE_START)
    parser.add_argument("--sample-stop", type=int, default=_SAMPLE_STOP)
    parser.add_argument("--segment-name", default=_SEGMENT_NAME)
    parser.add_argument("--side-root", type=Path)
    parser.add_argument("--live-root", type=Path)
    parser.add_argument(
        "--replace",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Atomically replace the live segment after a successful rebuild.",
    )
    parser.add_argument(
        "--swap-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Skip rematerialize/commit; validate an existing side rebuilt-segment "
            "and optionally replace the live segment."
        ),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--commit-samples", type=int, default=1024)
    parser.add_argument("--max-shard-samples", type=int, default=100_000)
    parser.add_argument("--max-batch-memory", type=int, default=1_000_000)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--write-workers", type=int, default=1)
    parser.add_argument("--write-prefetch", type=int, default=2)
    parser.add_argument(
        "--payload-integrity-level",
        choices=("fast", "normal", "full"),
        default="full",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
