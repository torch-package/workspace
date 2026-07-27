"""Encode fixed-speaker Qwen TTS audio into backend-native codec units."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from anydataset import AnyDataset, Source, Spec
from anydataset.types import (
    AudioItem,
    AudioView,
    Modality,
    Role,
    TextItem,
    TextView,
)
from anytrain.codec import SemanticAcousticCodes, load_semantic_acoustic
from torch import Tensor

from zhuyin.datasets.qwen_tts_speech import (
    QWEN_FIXED_SPEAKER_CODEC_DATASET,
    QwenFixedSpeakerCodecSample,
    write_qwen_fixed_speaker_codec_store,
)
from zhuyin.env import context, dynamic_home

DEFAULT_SPEAKER = "vivian"
DEFAULT_ROLE = Role.TARGET
DEFAULT_SOURCE_LIMIT = 1000


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        configure_args(args)
        started_at = time.perf_counter()
        output = prepare_fixed_speaker_codec(args)
        summary = {
            "codec": args.codec,
            "input_root": str(args.input_root),
            "output": str(output),
            "role": args.role.value,
            "speaker_id": args.speaker_id,
            "split": args.split,
            "seconds": time.perf_counter() - started_at,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def prepare_fixed_speaker_codec(args: argparse.Namespace) -> Path:
    output = args.output_root / args.codec / args.split
    if output.exists():
        if not args.overwrite:
            manifest = output / "manifest.json"
            ready = output / "_READY"
            if manifest.exists() and ready.exists():
                return output
            raise FileExistsError(
                f"output exists but is not a ready fixed-speaker codec store: {output}."
            )
        shutil.rmtree(output)

    entries = role_speaker_entries(
        args.input_root,
        role=args.role,
        speaker_id=args.speaker_id,
    )
    selected = entries[args.offset : args.offset + args.limit]
    if not selected:
        raise ValueError("no role-speaker samples match the requested role/speaker/offset/limit.")

    dataset = AnyDataset(
        Spec(source=Source.STORE, path=str(args.input_root), split=args.split)
    )
    backend = load_semantic_acoustic(args.codec, device=args.device)
    if isinstance(backend, torch.nn.Module):
        backend.eval()

    samples = [
        encode_entry(
            dataset[int(entry["flat_index"])],
            entry=entry,
            backend=backend,
            codec=args.codec,
            split=args.split,
        )
        for entry in selected
    ]
    return write_qwen_fixed_speaker_codec_store(
        args.output_root,
        samples,
        codec=args.codec,
        split=args.split,
        speaker_id=args.speaker_id,
        source={
            "kind": "wmt19_qwen_tts_role_speaker",
            "input_root": str(args.input_root),
            "role": args.role.value,
            "offset": str(args.offset),
            "limit": str(args.limit),
        },
    )


def role_speaker_entries(
    root: Path,
    *,
    role: Role,
    speaker_id: str,
) -> list[Mapping[str, Any]]:
    path = root / "role_speaker_manifest.json"
    if not path.exists():
        raise FileNotFoundError(
            f"input-root must contain role_speaker_manifest.json: {path}. "
            "Run prepare_wmt19_qwen_tts_role_speaker.py first."
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("role-speaker manifest must be a JSON object.")
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise TypeError("role-speaker manifest entries must be a list.")
    filtered = [
        entry
        for entry in entries
        if isinstance(entry, Mapping)
        and entry.get("role") == role.value
        and entry.get("speaker_id") == speaker_id
    ]
    if not filtered:
        raise ValueError(
            f"role-speaker manifest has no entries for role={role.value!r}, "
            f"speaker_id={speaker_id!r}."
        )
    return filtered


@torch.inference_mode()
def encode_entry(
    sample: Mapping[Any, Any],
    *,
    entry: Mapping[str, Any],
    backend: Any,
    codec: str,
    split: str,
) -> QwenFixedSpeakerCodecSample:
    text = _text(sample)
    waveform, sample_rate = _waveform(sample)
    codes = backend.tokenize(waveform.unsqueeze(0), sample_rate)
    semantic, acoustic = _codes(codes)
    source_index = _integer(entry.get("source_index"), name="source_index")
    flat_index = _integer(entry.get("flat_index"), name="flat_index")
    speaker_id = _string(entry.get("speaker_id"), name="speaker_id")
    duration = waveform.shape[-1] / sample_rate
    return QwenFixedSpeakerCodecSample(
        utterance_id=f"{split}-{source_index:08d}-{flat_index:08d}-{speaker_id}",
        speaker_id=speaker_id,
        text=text,
        sample_rate=sample_rate,
        codec=codec,
        semantic_units=semantic,
        acoustic_units=acoustic,
        duration=duration,
        split=split,
    )


def configure_args(args: argparse.Namespace) -> None:
    if args.input_root is None:
        args.input_root = (
            dynamic_home()
            / "datasets"
            / "wmt19_qwen_tts_role_speaker"
            / f"{args.split}_0_{args.source_limit}"
        )
    else:
        args.input_root = args.input_root.expanduser()
    if args.output_root is None:
        args.output_root = dynamic_home() / "datasets" / QWEN_FIXED_SPEAKER_CODEC_DATASET
    else:
        args.output_root = args.output_root.expanduser()
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--codec", type=_non_empty_str, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--speaker-id", type=_non_empty_str, default=DEFAULT_SPEAKER)
    parser.add_argument("--role", type=_role, default=DEFAULT_ROLE.value)
    parser.add_argument("--offset", type=_non_negative_int, default=0)
    parser.add_argument("--limit", type=_positive_int, default=1000)
    parser.add_argument("--source-limit", type=_positive_int, default=DEFAULT_SOURCE_LIMIT)
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if isinstance(args.role, str):
        args.role = _role(args.role)
    return args


def _text(sample: Mapping[Any, Any]) -> str:
    value = sample[(Role.DEFAULT, Modality.TEXT)]
    if not isinstance(value, TextItem):
        raise TypeError("Qwen fixed-speaker sample text must be a TextItem.")
    text = value.views.get(TextView.TEXT)
    if not isinstance(text, str) or not text:
        raise ValueError("Qwen fixed-speaker sample text must be non-empty.")
    return text


def _waveform(sample: Mapping[Any, Any]) -> tuple[Tensor, int]:
    value = sample[(Role.DEFAULT, Modality.AUDIO)]
    if not isinstance(value, AudioItem):
        raise TypeError("Qwen fixed-speaker sample audio must be an AudioItem.")
    payload = value.views.get(AudioView.WAVEFORM)
    if not isinstance(payload, tuple) or len(payload) != 2:
        raise TypeError("AudioView.WAVEFORM must be a (waveform, sample_rate) tuple.")
    waveform, sample_rate = payload
    if not isinstance(waveform, Tensor):
        raise TypeError("AudioView.WAVEFORM waveform must be a Tensor.")
    if waveform.dim() != 2:
        raise ValueError("AudioView.WAVEFORM waveform must have shape [channel, time].")
    if waveform.size(0) < 1 or waveform.size(1) < 1:
        raise ValueError("AudioView.WAVEFORM waveform must not be empty.")
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("AudioView.WAVEFORM sample rate must be a positive integer.")
    return waveform.contiguous(), sample_rate


def _codes(value: SemanticAcousticCodes) -> tuple[Tensor, Tensor]:
    if not isinstance(value, SemanticAcousticCodes):
        raise TypeError("codec backend tokenize() must return SemanticAcousticCodes.")
    semantic = _batched_units(value.semantic, name="semantic")
    acoustic = _batched_units(value.acoustic, name="acoustic")
    if semantic.size(0) != 1 or acoustic.size(0) != 1:
        raise ValueError("fixed-speaker codec preparation expects one sample per encode call.")
    return semantic[0].cpu().long().contiguous(), acoustic[0].cpu().long().contiguous()


def _batched_units(value: object, *, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} units must be a Tensor.")
    if value.dim() != 3 or value.size(1) < 1 or value.size(2) < 1:
        raise ValueError(f"{name} units must have shape [batch, unit, codebook].")
    if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
        raise TypeError(f"{name} units must contain integer IDs.")
    if bool((value < 0).any()):
        raise ValueError(f"{name} units must not contain negative IDs.")
    return value


def _role(value: str) -> Role:
    try:
        role = Role(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("role must be one of: source, target") from exc
    if role not in {Role.SOURCE, Role.TARGET}:
        raise argparse.ArgumentTypeError("role must be one of: source, target")
    return role


def _integer(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")
    return value


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive.")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative.")
    return parsed


def _string(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _non_empty_str(value: str) -> str:
    if value == "":
        raise argparse.ArgumentTypeError("value must be non-empty.")
    return value


if __name__ == "__main__":
    main()
