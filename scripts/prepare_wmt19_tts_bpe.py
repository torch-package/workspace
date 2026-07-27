"""Train a codec BPE tokenizer from the prepared WMT19 TTS data.

LongCat reads its prepared codec view. Stable Codec encodes the prepared waveform
store through the Stable Codec wrapper, then trains `anytrain.tokenizer.CodecBPE`
and saves the artifact under the static workspace BPE cache.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
from anydataset import AnyDataset
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample

from zhuyin.datasets.wmt19_tts import Codec, wmt19_tts, wmt19_tts_codec
from zhuyin.env import context
from zhuyin.tokenizers._codec_bpe_artifact import (
    DEFAULT_CODEBOOK_SIZES,
    DEFAULT_CODEC_NAME,
    DEFAULT_MAX_TOKEN_LENGTH,
    DEFAULT_MIN_FREQUENCY,
    DEFAULT_VOCAB_SIZE,
    artifact_path,
)
from zhuyin.tokenizers.codec_bpe import codec_bpe_path

if TYPE_CHECKING:
    from anytrain.codec import FrameCodec
    from anytrain.tokenizer import CodecBPE

STATE_FILE = "codec_bpe.json"
META_FILE = "meta.json"
EVAL_FILE = "eval.json"


def load_codec(codec_name: str, device: str | None = None) -> FrameCodec:
    """Load a codec through the workspace codec workflow."""

    if __package__:
        from ._wmt19_tts_codec import load_codec as load
    else:
        from _wmt19_tts_codec import load_codec as load

    return load(codec_name, device)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command line tokenizer preparation entry."""

    args = parse_args(argv)
    with context():
        summary = run(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def run(args: argparse.Namespace) -> dict[str, object]:
    """Train or reuse the configured WMT19 TTS codec BPE artifact."""

    args.codec_name = canonical_codec_name(args.codec_name)
    raw_dataset, dataset, codebook_sizes, make_corpus = training_input(args)
    artifact = artifact_path(
        codec_name=args.codec_name,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        max_token_length=args.max_token_length,
        codebook_sizes=codebook_sizes,
        sample_limit=args.sample_limit,
    )
    artifact_dir = codec_bpe_path(root=args.bpe_root, artifact=artifact)
    if (
        artifact_dir.exists()
        and not args.overwrite
        and not (artifact_dir / STATE_FILE).exists()
    ):
        raise FileExistsError(
            f"BPE artifact directory exists without {STATE_FILE}: {artifact_dir}"
        )
    if artifact_dir.exists() and args.overwrite:
        shutil.rmtree(artifact_dir)

    from anytrain.tokenizer import CodecBPE

    if (artifact_dir / STATE_FILE).exists():
        bpe = CodecBPE.from_pretrained(artifact_dir)
    else:
        bpe = CodecBPE.train(
            make_corpus,
            codebook_sizes=codebook_sizes,
            vocab_size=args.vocab_size,
            min_frequency=args.min_frequency,
            max_token_length=args.max_token_length,
            show_progress=args.show_progress,
        )
        artifact_dir.mkdir(parents=True, exist_ok=False)
        bpe.save_pretrained(artifact_dir)
        write_meta(artifact_dir, args, raw_dataset.spec.to_dict(), codebook_sizes)
    return summarize(artifact_dir, bpe, make_corpus)


def training_input(
    args: argparse.Namespace,
) -> tuple[
    AnyDataset,
    Sequence[Sample],
    tuple[int, ...],
    Callable[[], Iterable[list[list[int]]]],
]:
    """Resolve the dataset, codebook contract, and replayable BPE corpus."""

    if args.codec_name == "longcat":
        raw_dataset = wmt19_tts_codec(
            codec=Codec.LONGCAT,
            root=args.root,
            split=args.split,
        )
        dataset = cast(Sequence[Sample], raw_dataset)
        codebook_sizes = tuple(args.codebook_sizes or DEFAULT_CODEBOOK_SIZES)
        return (
            raw_dataset,
            dataset,
            codebook_sizes,
            corpus_factory(dataset, sample_limit=args.sample_limit),
        )

    if args.codec_name == "stable_codec":
        codec = load_codec(args.codec_name, device=args.device)
        actual_sizes = tuple(int(size) for size in codec.codebook_sizes)
        requested_sizes = (
            None
            if args.codebook_sizes is None
            else tuple(args.codebook_sizes)
        )
        if requested_sizes is not None and requested_sizes != actual_sizes:
            raise ValueError(
                "Stable Codec codebook sizes are fixed by the loaded codec: "
                f"requested {requested_sizes}, got {actual_sizes}."
            )
        raw_dataset = wmt19_tts(root=args.root, split=args.split)
        dataset = cast(Sequence[Sample], raw_dataset)
        return (
            raw_dataset,
            dataset,
            actual_sizes,
            encoded_corpus_factory(
                dataset,
                codec,
                sample_limit=args.sample_limit,
            ),
        )

    raise ValueError(
        f"Unsupported BPE codec {args.codec_name!r}; expected 'longcat' or 'stable_codec'."
    )


def canonical_codec_name(codec_name: str) -> str:
    """Normalize the public Stable Codec alias used by legacy jobs."""

    if codec_name == "stable":
        return "stable_codec"
    return codec_name


def corpus_factory(
    dataset: Sequence[Sample],
    *,
    sample_limit: int | None = None,
) -> Callable[[], Iterable[list[list[int]]]]:
    """Return a replayable corpus factory for multi-pass BPE training."""

    return partial(corpus, dataset, sample_limit=sample_limit)


def encoded_corpus_factory(
    dataset: Sequence[Sample],
    codec: FrameCodec,
    *,
    sample_limit: int | None = None,
) -> Callable[[], Iterable[list[list[int]]]]:
    """Return a replayable corpus that encodes waveform samples on demand."""

    return partial(encoded_corpus, dataset, codec=codec, sample_limit=sample_limit)


def corpus(
    dataset: Sequence[Sample],
    *,
    sample_limit: int | None = None,
) -> Iterable[list[list[int]]]:
    """Yield source and target semantic ids as single-codebook BPE frames."""

    for sample in islice((dataset[index] for index in range(len(dataset))), sample_limit):
        for role in (Role.SOURCE, Role.TARGET):
            frames = frames_for(sample, role)
            if frames:
                yield frames


def encoded_corpus(
    dataset: Sequence[Sample],
    *,
    codec: FrameCodec,
    sample_limit: int | None = None,
) -> Iterable[list[list[int]]]:
    """Yield source and target Stable Codec frames from waveform samples."""

    for sample in islice((dataset[index] for index in range(len(dataset))), sample_limit):
        for role in (Role.SOURCE, Role.TARGET):
            frames = encoded_frames_for(sample, role, codec)
            if frames:
                yield frames


def frames_for(sample: Sample, role: Role) -> list[list[int]]:
    """Return LongCat semantic ids for one role as BPE frames."""

    audio = cast(AudioItem, sample[role, Modality.AUDIO])
    view = audio.views[AudioView.LONGCAT]
    values = view[:, 0].reshape(-1).detach().cpu().tolist()
    return [[int(value)] for value in values]


def encoded_frames_for(
    sample: Sample,
    role: Role,
    codec: FrameCodec,
) -> list[list[int]]:
    """Encode one waveform item as complete codec frames."""

    audio = cast(AudioItem, sample[role, Modality.AUDIO])
    payload = audio.views.get(AudioView.WAVEFORM)
    if not isinstance(payload, tuple) or len(payload) != 2:
        raise TypeError("AudioView.WAVEFORM must be a (waveform, sample_rate) tuple.")

    waveform, sample_rate = payload
    if not isinstance(waveform, torch.Tensor):
        raise TypeError("AudioView.WAVEFORM waveform must be a Tensor.")
    if waveform.ndim != 2:
        raise ValueError("AudioView.WAVEFORM waveform must have shape [channel, time].")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("AudioView.WAVEFORM sample rate must be a positive integer.")

    codes = codec.encode(waveform.unsqueeze(0), sample_rate)
    if not isinstance(codes, torch.Tensor) or codes.ndim != 3 or codes.shape[0] != 1:
        raise ValueError("codec.encode must return codes with shape [1, frame, codebook].")
    if codes.shape[-1] != len(codec.codebook_sizes):
        raise ValueError("codec.encode returned an unexpected number of codebooks.")
    return [
        [int(value) for value in frame]
        for frame in codes[0].detach().cpu().tolist()
    ]


def write_meta(
    artifact_dir: Path,
    args: argparse.Namespace,
    dataset_meta: dict[str, object],
    codebook_sizes: tuple[int, ...],
) -> None:
    """Write the tokenizer artifact metadata."""

    meta: dict[str, object] = {
        "codec_name": args.codec_name,
        "vocab_size": args.vocab_size,
        "min_frequency": args.min_frequency,
        "max_token_length": args.max_token_length,
        "codebook_sizes": list(codebook_sizes),
        "datasets": [dataset_meta],
    }
    if args.sample_limit is not None:
        meta["sample_limit"] = args.sample_limit
    (artifact_dir / META_FILE).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def summarize(
    artifact_dir: Path,
    bpe: CodecBPE,
    make_corpus: Callable[[], Iterable[list[list[int]]]],
) -> dict[str, object]:
    """Evaluate a BPE artifact and return the command output payload."""

    payload = _json_payload(
        {
            "actual_vocab_size": bpe.vocab_size,
            "artifact_dir": str(artifact_dir),
            "eval": bpe.evaluate(make_corpus()),
        }
    )
    (artifact_dir / EVAL_FILE).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def _json_payload(payload: dict[str, object]) -> dict[str, object]:
    return cast(
        dict[str, object],
        json.loads(json.dumps(payload, ensure_ascii=False, sort_keys=True)),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""

    parser = argparse.ArgumentParser(description="Train codec BPE for WMT19 TTS.")
    parser.add_argument("codec", nargs="?", choices=("longcat", "stable", "stable_codec"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--bpe-root", type=Path)
    parser.add_argument(
        "--codec-name",
        choices=(DEFAULT_CODEC_NAME, "stable", "stable_codec"),
        default=None,
    )
    parser.add_argument("--device")
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--min-frequency", type=int, default=DEFAULT_MIN_FREQUENCY)
    parser.add_argument("--max-token-length", type=int, default=DEFAULT_MAX_TOKEN_LENGTH)
    parser.add_argument(
        "--codebook-sizes",
        type=int,
        nargs="+",
        default=None,
    )
    parser.add_argument("--sample-limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--show-progress", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    positional = None if args.codec is None else canonical_codec_name(args.codec)
    option = None if args.codec_name is None else canonical_codec_name(args.codec_name)
    if positional is not None and option is not None and positional != option:
        parser.error("positional codec and --codec-name must select the same codec")
    args.codec_name = option or positional or DEFAULT_CODEC_NAME
    return args


if __name__ == "__main__":
    main()
