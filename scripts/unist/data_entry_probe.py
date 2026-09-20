"""Read-only audit of the UniST -> reconstruction -> pre-VQ data entrance.

This probe deliberately does not instantiate BiCodec or GLM.  It opens the
published UniST source, follows the append-only waveform/token views through
``open_live()``, and compares their stable sample IDs and length metadata with
the already committed pre-VQ store.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from anydataset.types import Modality, Role

from zhuyin.datasets.unist import DEFAULT_DATASET_REVISION, UniST


def _sample_id(dataset: Any, index: int) -> str:
    value = dataset.sample_id(index)
    if not isinstance(value, str) or not value:
        raise TypeError(f"dataset sample_id({index}) is not a non-empty string")
    return value


def _audio_summary(sample: Any, role: Role) -> dict[str, Any]:
    item = sample[(role, Modality.AUDIO)]
    result: dict[str, Any] = {}
    for view, value in item.views.items():
        name = str(getattr(view, "value", view))
        if torch.is_tensor(value):
            result[name] = {"shape": list(value.shape), "dtype": str(value.dtype)}
        elif isinstance(value, dict):
            result[name] = {
                str(key): {
                    "shape": list(entry.shape),
                    "dtype": str(entry.dtype),
                }
                if torch.is_tensor(entry)
                else type(entry).__name__
                for key, entry in value.items()
            }
        else:
            result[name] = type(value).__name__
    return result


def _live_snapshot(resource: Any, label: str, limit: int) -> dict[str, Any]:
    result: dict[str, Any] = {"label": label}
    try:
        live = resource.open_live(timeout=2.0, poll_interval=0.1)
        result["len"] = len(live)
        result["sealed"] = getattr(live, "sealed", None)
        result["sample_ids"] = [_sample_id(live, i) for i in range(min(limit, len(live)))]
        close = getattr(live, "close", None)
        if callable(close):
            close()
    except Exception as error:  # report unavailable optional views, do not hide source errors
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train")
    parser.add_argument("--revision", default=DEFAULT_DATASET_REVISION)
    parser.add_argument("--waveform-root", type=Path)
    parser.add_argument("--pre-vq-root", type=Path)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")

    source = UniST(split=args.split, revision=args.revision)
    waveform = source.decode_bicodec(root=args.waveform_root)
    pre_vq = waveform.pre_vq(root=args.pre_vq_root) if args.pre_vq_root else waveform.pre_vq()

    report: dict[str, Any] = {
        "split": args.split,
        "revision": args.revision,
        "source": {},
        "waveform_status": waveform.status().to_dict(),
        "pre_vq_status": pre_vq.status().to_dict(),
        "live": {
            "waveform": _live_snapshot(waveform, "waveform", args.limit),
            "glm4_token": _live_snapshot(waveform.tokenize("glm4"), "glm4_token", args.limit),
        },
    }

    source_dataset = source.load()
    try:
        report["source"]["len"] = len(source_dataset)
        report["source"]["sample_ids"] = [
            _sample_id(source_dataset, i) for i in range(min(args.limit, len(source_dataset)))
        ]
        rows: list[dict[str, Any]] = []
        for index in range(min(args.limit, len(source_dataset))):
            sample = source_dataset[index]
            sid = _sample_id(source_dataset, index)
            row: dict[str, Any] = {
                "index": index,
                "sample_id": sid,
                "source_audio": _audio_summary(sample, Role.SOURCE),
                "target_audio": _audio_summary(sample, Role.TARGET),
            }
            rows.append(row)
        report["source"]["rows"] = rows
    finally:
        close = getattr(source_dataset, "close", None)
        if callable(close):
            close()

    try:
        store = pre_vq.open()
        records = store.records()
        report["pre_vq_records"] = [
            {
                "sample_id": row.sample_id,
                "source_index": row.source_index,
                "semantic_length": row.semantic_length,
                "pre_vq_length": row.pre_vq_length,
                "token_length": row.token_length,
            }
            for row in records[: args.limit]
        ]
        report["checks"] = {
            "pre_vq_rows_contiguous": all(
                row.source_index == index for index, row in enumerate(records)
            ),
            "pre_vq_feature_token_lengths_equal": all(
                row.pre_vq_length == row.token_length for row in records
            ),
            "pre_vq_ids_match_source_prefix": report["source"]["sample_ids"][: len(records)]
            == [row.sample_id for row in records[: len(report["source"]["sample_ids"])]],
        }
    except Exception as error:
        report["pre_vq_error"] = f"{type(error).__name__}: {error}"

    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
