"""Re-extract one pending pre-VQ shard and locate ID-gate mismatches.

The writer refuses a shard when stored features re-quantize to different IDs
than extraction.  This entry reconstructs that shard without writing and
compares GPU/CPU and official/local quantization paths for the disagreeing
frames.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample
from torch import Tensor

from scripts._io import write_json
from zhuyin.datasets.unist import DEFAULT_DATASET_REVISION, UniST
from zhuyin.env import dynamic_home
from zhuyin.tokenizers.glm4_pre_vq import (
    GLM4PreVQTokenizer,
    glm4_pre_vq_tokenizer,
    nearest_codebook_ids,
)

_SAMPLE_RATE = 16_000


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    waveform = UniST(split=args.split, revision=args.revision).decode_bicodec(
        root=args.waveform_root
    )
    dataset = waveform.load()
    stop = args.start + args.count
    if stop > len(dataset):
        raise RuntimeError(
            f"requested [{args.start}, {stop}) exceeds waveform coverage {len(dataset)}."
        )
    tokenizer = glm4_pre_vq_tokenizer(
        args.device,
        verify_forward_tokens=not args.skip_forward_token_check,
    )
    records = _extract_range(
        dataset,
        tokenizer,
        start=args.start,
        stop=stop,
        batch_size=args.batch_size,
        role=Role.SOURCE if args.role == "source" else Role.TARGET,
    )
    report = diagnose_records(
        records,
        tokenizer,
        storage_dtype=args.feature_dtype,
        start=args.start,
    )
    report["waveform_root"] = str(args.waveform_root) if args.waveform_root is not None else None
    report["device"] = args.device
    write_json(args.output, report)
    print(json.dumps(_summary(report), ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


def diagnose_records(
    records: Sequence[dict[str, Any]],
    tokenizer: GLM4PreVQTokenizer,
    *,
    storage_dtype: str,
    start: int,
) -> dict[str, Any]:
    """Compare extraction IDs with re-quantization of the would-be stored tensor."""

    if not records:
        raise ValueError("diagnose_records requires at least one extracted row.")
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
        storage_dtype
    ]
    stored = torch.cat(
        [record["features"].detach().to(dtype=dtype, device="cpu") for record in records],
        dim=0,
    )
    extract_ids = torch.cat(
        [record["ids"].detach().to(dtype=torch.long, device="cpu") for record in records],
        dim=0,
    )
    codebook = tokenizer.codebook.detach().float().contiguous()
    model = getattr(tokenizer.backend, "model", None)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("GLM-4 backend must expose an nn.Module model.")
    paths = quantization_path_ids(stored, codebook, model, tokenizer.device)
    mismatches = {name: _mismatch_count(extract_ids, ids) for name, ids in paths.items()}
    disagree = torch.zeros(extract_ids.numel(), dtype=torch.bool)
    for ids in paths.values():
        disagree |= extract_ids != ids.cpu()
    frames = _frame_reports(
        records,
        stored,
        extract_ids,
        codebook,
        paths,
        disagree.nonzero(as_tuple=False).flatten().tolist(),
        start=start,
    )
    return {
        "start": start,
        "count": len(records),
        "frames": int(extract_ids.numel()),
        "storage_dtype": storage_dtype,
        "tokenizer_device": str(tokenizer.device),
        "codebook_extract_device": str(tokenizer.codebook.device),
        "mismatch_counts": mismatches,
        "mismatch_frames": frames,
        "sample_ids": [record["sample_id"] for record in records[:8]],
    }


def quantization_path_ids(
    stored: Tensor,
    codebook: Tensor,
    model: torch.nn.Module,
    device: torch.device,
) -> dict[str, Tensor]:
    """Re-quantize stored features under CPU/GPU and official/local VQ."""

    cpu_codebook = codebook.detach().float().cpu().contiguous()
    cpu_features = stored.detach().float().cpu().contiguous()
    official = import_module(type(model).__module__).vector_quantize
    paths = {
        "cpu_local": nearest_codebook_ids(cpu_features, cpu_codebook),
        "cpu_official": _official_ids(official, cpu_features, cpu_codebook),
    }
    if device.type == "cuda":
        gpu_codebook = codebook.detach().float().to(device=device).contiguous()
        gpu_features = stored.detach().float().to(device=device).contiguous()
        with _tf32_disabled():
            paths["gpu_local"] = nearest_codebook_ids(gpu_features, gpu_codebook).cpu()
            paths["gpu_official"] = _official_ids(official, gpu_features, gpu_codebook).cpu()
    return paths


def _extract_range(
    dataset: object,
    tokenizer: GLM4PreVQTokenizer,
    *,
    start: int,
    stop: int,
    batch_size: int,
    role: Role,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for offset in range(start, stop, batch_size):
        indexes = tuple(range(offset, min(offset + batch_size, stop)))
        samples = tuple(dataset[index] for index in indexes)  # type: ignore[index]
        sample_ids = tuple(_sample_id(dataset, index) for index in indexes)
        audio, lengths = _waveform_batch(samples, role)
        print(
            f"extract [{indexes[0]}, {indexes[-1] + 1}) {len(records)}/{stop - start}",
            flush=True,
        )
        targets = tokenizer.extract_padded(audio, _SAMPLE_RATE, lengths)
        for batch_index, (source_index, sample_id) in enumerate(
            zip(indexes, sample_ids, strict=True)
        ):
            features, ids = targets.row(batch_index)
            records.append(
                {
                    "source_index": source_index,
                    "sample_id": sample_id,
                    "features": features.detach().float().cpu().contiguous(),
                    "ids": ids.detach().to(dtype=torch.long, device="cpu").contiguous(),
                }
            )
    return records


def _frame_reports(
    records: Sequence[dict[str, Any]],
    stored: Tensor,
    extract_ids: Tensor,
    codebook: Tensor,
    paths: dict[str, Tensor],
    frame_indexes: Sequence[int],
    *,
    start: int,
) -> list[dict[str, Any]]:
    cpu_codebook = codebook.detach().float().cpu()
    locator = _frame_locator(records, start)
    reports: list[dict[str, Any]] = []
    for frame_index in frame_indexes[:32]:
        source_index, sample_id, local_index = locator[frame_index]
        vector = stored[frame_index].detach().float().cpu()
        extract_id = int(extract_ids[frame_index].item())
        path_ids = {name: int(ids[frame_index].cpu().item()) for name, ids in paths.items()}
        candidates = tuple(dict.fromkeys((extract_id, *path_ids.values())))
        distances = {
            code: float(torch.linalg.vector_norm(vector - cpu_codebook[code]).item())
            for code in candidates
        }
        ordered = sorted(distances.items(), key=lambda item: (item[1], item[0]))
        margin = None
        if len(ordered) >= 2:
            margin = ordered[1][1] - ordered[0][1]
        reports.append(
            {
                "shard_frame": frame_index,
                "source_index": source_index,
                "sample_id": sample_id,
                "frame_in_utterance": local_index,
                "extract_id": extract_id,
                "path_ids": path_ids,
                "l2_to_candidates": {str(code): distance for code, distance in ordered},
                "nearest_margin": margin,
            }
        )
    return reports


def _frame_locator(
    records: Sequence[dict[str, Any]],
    start: int,
) -> list[tuple[int, str, int]]:
    locator: list[tuple[int, str, int]] = []
    for record in records:
        length = int(record["ids"].shape[0])
        source_index = int(record["source_index"])
        sample_id = str(record["sample_id"])
        for local_index in range(length):
            locator.append((source_index, sample_id, local_index))
        if source_index < start:
            raise RuntimeError("extracted source_index precedes the requested start.")
    return locator


def _waveform_batch(samples: Sequence[Sample], role: Role) -> tuple[Tensor, Tensor]:
    rows: list[Tensor] = []
    for sample in samples:
        audio = sample.get((role, Modality.AUDIO))
        if not isinstance(audio, AudioItem):
            raise TypeError(f"UniST sample has no {role} audio item.")
        value = audio.views.get(AudioView.WAVEFORM)
        if (
            not isinstance(value, tuple)
            or len(value) != 2
            or value[1] != _SAMPLE_RATE
            or not isinstance(value[0], Tensor)
        ):
            raise ValueError("reconstructed UniST waveform must be a 16 kHz tensor.")
        waveform = value[0]
        if waveform.ndim != 2 or waveform.shape[0] != 1 or waveform.shape[1] == 0:
            raise ValueError("reconstructed UniST waveform must have shape [1, time].")
        rows.append(waveform.detach().float().cpu().contiguous())
    lengths = torch.tensor([row.shape[1] for row in rows], dtype=torch.long)
    maximum = int(lengths.max().item())
    padded = rows[0].new_zeros((len(rows), 1, maximum))
    for index, row in enumerate(rows):
        padded[index, :, : row.shape[1]] = row
    return padded, lengths


def _sample_id(dataset: object, index: int) -> str:
    method = getattr(dataset, "sample_id", None)
    if not callable(method):
        raise TypeError("waveform dataset must expose sample_id().")
    value = method(index)
    if not isinstance(value, str) or not value:
        raise TypeError("sample_id() must return a non-empty string.")
    return value


def _official_ids(function: Any, features: Tensor, codebook: Tensor) -> Tensor:
    output = function(features, codebook)
    if not isinstance(output, tuple) or len(output) != 3:
        raise RuntimeError("GLM vector_quantize() returned an unsupported value.")
    return output[1].reshape(-1).detach().to(dtype=torch.long, device="cpu").contiguous()


def _mismatch_count(left: Tensor, right: Tensor) -> int:
    return int((left.cpu() != right.cpu()).sum().item())


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "start": report["start"],
        "count": report["count"],
        "frames": report["frames"],
        "mismatch_counts": report["mismatch_counts"],
        "mismatch_frames": report["mismatch_frames"],
        "output_keys": sorted(report),
    }


@contextmanager
def _tf32_disabled():
    cudnn = torch.backends.cudnn
    matmul = torch.backends.cuda.matmul
    previous_cudnn = cudnn.allow_tf32
    previous_matmul = matmul.allow_tf32
    cudnn.allow_tf32 = False
    matmul.allow_tf32 = False
    try:
        yield
    finally:
        cudnn.allow_tf32 = previous_cudnn
        matmul.allow_tf32 = previous_matmul


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train")
    parser.add_argument("--revision", default=DEFAULT_DATASET_REVISION)
    parser.add_argument("--role", choices=("source", "target"), default="source")
    parser.add_argument("--waveform-root", type=Path)
    parser.add_argument("--start", type=int, default=37376)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--feature-dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-forward-token-check", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=dynamic_home() / "debug_unist_pvq_id_gate.json",
    )
    args = parser.parse_args(argv)
    if args.start < 0 or args.count <= 0 or args.batch_size <= 0:
        parser.error("--start must be >= 0 and --count/--batch-size must be positive.")
    return args


if __name__ == "__main__":
    raise SystemExit(main())
