"""Prepare BiCodec token sidecars for an existing prepared audio store."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch
from anydataset import AnyDataset, Source, Spec
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample

DEFAULT_REF_POLICY = "self"
DEFAULT_SPLIT = "train"
TOKEN_DIR_NAME = "tokens"


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    configure_args(args)

    started_at = time.perf_counter()
    result = prepare_bicodec_sidecar(args)
    result["seconds"] = time.perf_counter() - started_at
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


def prepare_bicodec_sidecar(args: argparse.Namespace) -> dict[str, Any]:
    if args.ref_policy != DEFAULT_REF_POLICY:
        raise ValueError(f"unsupported BiCodec reference policy: {args.ref_policy}")

    dataset = store_dataset(args.input_dir, args.split)
    count = selected_count(dataset, args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.token_dir.mkdir(parents=True, exist_ok=True)

    codec = load_bicodec(args)
    encoded = 0
    reused = 0
    rows = []
    for flat_index in range(count):
        path = token_path(args.token_dir, flat_index)
        if path.exists() and args.resume:
            reused += 1
        else:
            sample = cast(Sample, dataset[flat_index])
            audio, sample_rate = waveform(sample)
            tokens = codec.encode(audio, sample_rate)
            save_tokens(path, tokens)
            encoded += 1
        rows.append(sample_row(flat_index, path, args.output_dir))

    missing = [index for index in range(count) if not token_path(args.token_dir, index).exists()]
    if missing:
        raise RuntimeError(f"missing BiCodec token sidecars for indexes: {missing[:10]}")

    write_samples(args.samples_path, rows)
    metadata = build_metadata(args, sample_count=count, encoded=encoded, reused=reused)
    write_json(args.metadata_path, metadata)
    args.ready_path.write_text("ready\n", encoding="utf-8")
    return {
        "encoded": encoded,
        "metadata_path": str(args.metadata_path),
        "output_dir": str(args.output_dir),
        "ready_path": str(args.ready_path),
        "reused": reused,
        "sample_count": count,
        "samples_path": str(args.samples_path),
    }


def load_bicodec(args: argparse.Namespace):
    from anytrain.codec.bicodec import BiCodec

    return BiCodec.from_pretrained(device=args.device)


def store_dataset(input_dir: Path, split: str) -> AnyDataset:
    return AnyDataset(Spec(source=Source.STORE, path=str(input_dir), split=split))


def selected_count(dataset: AnyDataset, limit: int | None) -> int:
    available = len(dataset)
    if limit is None:
        return available
    return min(limit, available)


def waveform(sample: Sample) -> tuple[torch.Tensor, int]:
    item = cast(AudioItem, sample[Role.DEFAULT, Modality.AUDIO])
    raw, sample_rate = item.views[AudioView.WAVEFORM]
    return mono_batch(torch.as_tensor(raw, dtype=torch.float32)), int(sample_rate)


def mono_batch(waveform: torch.Tensor) -> torch.Tensor:
    if waveform.dim() == 1:
        channels_first = waveform.unsqueeze(0)
    elif waveform.dim() == 2:
        if waveform.size(0) == 1:
            channels_first = waveform
        elif waveform.size(1) == 1:
            channels_first = waveform.transpose(0, 1)
        else:
            raise ValueError(
                "BiCodec sidecar expects mono waveform shaped [time], [1, time], or [time, 1]."
            )
    else:
        raise ValueError("BiCodec sidecar expects one unbatched waveform per store sample.")
    return channels_first.unsqueeze(0)


def save_tokens(path: Path, tokens: Any) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {
        "global_tokens": tokens.global_tokens.detach().cpu().contiguous(),
        "semantic": tokens.semantic.detach().cpu().contiguous(),
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    save_file(tensors, tmp_path)
    tmp_path.replace(path)


def token_path(token_dir: Path, flat_index: int) -> Path:
    return token_dir / f"{flat_index:06d}.safetensors"


def sample_row(flat_index: int, path: Path, output_dir: Path) -> dict[str, Any]:
    return {
        "flat_index": flat_index,
        "token_path": path.relative_to(output_dir).as_posix(),
    }


def build_metadata(
    args: argparse.Namespace,
    *,
    sample_count: int,
    encoded: int,
    reused: int,
) -> dict[str, Any]:
    return {
        "codec": "bicodec",
        "encoded": encoded,
        "format": "bicodec_sidecar_v1",
        "input_dir": str(args.input_dir),
        "metadata": "metadata.json",
        "ref_policy": args.ref_policy,
        "resume": args.resume,
        "reused": reused,
        "sample_count": sample_count,
        "samples": "samples.jsonl",
        "split": args.split,
        "token_dir": TOKEN_DIR_NAME,
    }


def write_samples(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def configure_args(args: argparse.Namespace) -> None:
    args.input_dir = args.input_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.token_dir = args.output_dir / TOKEN_DIR_NAME
    args.samples_path = args.output_dir / "samples.jsonl"
    args.metadata_path = args.output_dir / "metadata.json"
    args.ready_path = args.output_dir / ".ready"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--ref-policy",
        choices=(DEFAULT_REF_POLICY,),
        default=DEFAULT_REF_POLICY,
    )
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(resume=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
