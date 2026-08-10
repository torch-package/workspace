"""Train semantic-only CodecBPE for a materialized BiCodec tokenizer grid.

The input store remains the raw structured BiCodec tokenizer view. This workflow reads
only ``AudioView.BICODEC["semantic"]`` from each flat speaker-grid cell and
writes an external tokenizer artifact; fixed-length global codes never enter
the BPE corpus.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample

from zhuyin.datasets.wmt19 import qwen_tts
from zhuyin.datasets.wmt19.qwen_tts import (
    SPEAKER_GRID_DEFAULT_VARIANT,
    speaker_grid_root,
)
from zhuyin.env import context
from zhuyin.tokenizers._codec_bpe_artifact import (
    DEFAULT_MAX_TOKEN_LENGTH,
    DEFAULT_MIN_FREQUENCY,
    DEFAULT_VOCAB_SIZE,
    artifact_name,
)
from zhuyin.tokenizers.codec_bpe import codec_bpe_path

if TYPE_CHECKING:
    from anytrain.audio.bpe import CodecBPE

STATE_FILE = "codec_bpe.json"
META_FILE = "meta.json"
EVAL_FILE = "eval.json"
SEMANTIC_CODEBOOK_SIZES = (8192,)


@dataclass(frozen=True)
class BPEConfig:
    """Typed configuration for one BiCodec semantic BPE artifact."""

    root: Path | None
    split: str
    variant: str
    bpe_root: Path | None
    vocab_size: int
    min_frequency: int
    max_token_length: int | None
    sample_limit: int | None
    overwrite: bool
    show_progress: bool


def main(argv: Sequence[str] | None = None) -> None:
    """Run the BiCodec semantic BPE preparation entry."""

    args = parse_args(argv)
    with context():
        summary = run(config_from_args(args))
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def run(config: BPEConfig) -> dict[str, object]:
    """Train or reuse a semantic-only BPE artifact for the speaker grid."""

    store_root = speaker_grid_root(
        config.root,
        tokenizer=qwen_tts.Tokenizer.BICODEC.value,
        variant=config.variant,
    )
    grid = qwen_tts.speaker_grid(
        root=store_root,
        tokenizer=qwen_tts.Tokenizer.BICODEC,
        split=config.split,
    ).load()
    dataset = cast(Sequence[Sample], grid.cells)
    make_corpus = corpus_factory(dataset, sample_limit=config.sample_limit)
    artifact = Path("bicodec") / "semantic" / artifact_name(
        vocab_size=config.vocab_size,
        min_frequency=config.min_frequency,
        max_token_length=config.max_token_length,
        codebook_sizes=SEMANTIC_CODEBOOK_SIZES,
    )
    if config.sample_limit is not None:
        artifact = artifact.with_name(f"{artifact.name}_samples_{config.sample_limit}")
    artifact_dir = codec_bpe_path(root=config.bpe_root, artifact=artifact)
    if artifact_dir.exists() and not config.overwrite and not (artifact_dir / STATE_FILE).exists():
        raise FileExistsError(
            f"BPE artifact directory exists without {STATE_FILE}: {artifact_dir}"
        )
    if artifact_dir.exists() and config.overwrite:
        shutil.rmtree(artifact_dir)

    from anytrain.audio.bpe import CodecBPE

    if (artifact_dir / STATE_FILE).exists():
        bpe = CodecBPE.from_pretrained(artifact_dir)
    else:
        bpe = CodecBPE.train(
            make_corpus,
            codebook_sizes=SEMANTIC_CODEBOOK_SIZES,
            vocab_size=config.vocab_size,
            min_frequency=config.min_frequency,
            max_token_length=config.max_token_length,
            show_progress=config.show_progress,
        )
        artifact_dir.mkdir(parents=True, exist_ok=False)
        bpe.save_pretrained(artifact_dir)
        write_meta(
            artifact_dir,
            config,
            cast(Any, grid.cells).spec.to_dict(),
            store_root=store_root,
        )
    return summarize(artifact_dir, bpe, make_corpus)


def corpus_factory(
    dataset: Sequence[Sample],
    *,
    sample_limit: int | None = None,
) -> Callable[[], Iterable[list[list[int]]]]:
    """Return a replayable semantic-only corpus factory."""

    return partial(corpus, dataset, sample_limit=sample_limit)


def corpus(
    dataset: Sequence[Sample],
    *,
    sample_limit: int | None = None,
) -> Iterable[list[list[int]]]:
    """Yield raw BiCodec semantic frames from flat speaker-grid cells."""

    for sample in islice((dataset[index] for index in range(len(dataset))), sample_limit):
        frames = semantic_frames_for(sample)
        if frames:
            yield frames


def semantic_frames_for(sample: Sample) -> list[list[int]]:
    """Return one cell's semantic frames without adding global codes to the corpus."""

    audio = sample.get((Role.DEFAULT, Modality.AUDIO))
    if not isinstance(audio, AudioItem):
        raise TypeError("BiCodec speaker-grid cell must contain default-role audio.")
    view = audio.views.get(AudioView.BICODEC)
    if not isinstance(view, Mapping):
        raise TypeError("AudioView.BICODEC must contain structured stream tensors.")
    fields = set(view)
    if "acoustic" in fields:
        raise ValueError(
            "AudioView.BICODEC uses the legacy 'acoustic' field; run "
            "python -m scripts.anydataset_store.bicodec_global first."
        )
    if fields != {"semantic", "global"}:
        raise ValueError(
            "AudioView.BICODEC must contain exactly 'semantic' and 'global'."
        )
    semantic = view["semantic"]
    if not isinstance(semantic, torch.Tensor):
        raise TypeError("AudioView.BICODEC semantic stream must be a Tensor.")
    if semantic.ndim != 2 or semantic.shape[-1] != 1:
        raise ValueError("BiCodec semantic stream must have shape [frame, 1].")
    if semantic.dtype == torch.bool or semantic.is_floating_point() or semantic.is_complex():
        raise TypeError("BiCodec semantic stream must contain integer ids.")
    if bool((semantic < 0).any()) or bool((semantic >= SEMANTIC_CODEBOOK_SIZES[0]).any()):
        raise ValueError(
            "BiCodec semantic stream must contain ids in "
            f"[0, {SEMANTIC_CODEBOOK_SIZES[0]})."
        )
    return [[int(value)] for value in semantic[:, 0].detach().cpu().tolist()]


def write_meta(
    artifact_dir: Path,
    config: BPEConfig,
    dataset_meta: dict[str, object],
    *,
    store_root: Path,
) -> None:
    """Write the semantic tokenizer artifact metadata."""

    meta: dict[str, object] = {
        "codec_name": "bicodec",
        "stream": "semantic",
        "vocab_size": config.vocab_size,
        "min_frequency": config.min_frequency,
        "max_token_length": config.max_token_length,
        "codebook_sizes": list(SEMANTIC_CODEBOOK_SIZES),
        "store_root": str(store_root),
        "datasets": [dataset_meta],
    }
    if config.sample_limit is not None:
        meta["sample_limit"] = config.sample_limit
    (artifact_dir / META_FILE).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def summarize(
    artifact_dir: Path,
    bpe: CodecBPE,
    make_corpus: Callable[[], Iterable[list[list[int]]]],
) -> dict[str, object]:
    """Evaluate the tokenizer and persist the JSON-safe report."""

    payload = cast(
        dict[str, object],
        json.loads(
            json.dumps(
                {
                    "actual_vocab_size": bpe.vocab_size,
                    "artifact_dir": str(artifact_dir),
                    "eval": bpe.evaluate(make_corpus()),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        ),
    )
    (artifact_dir / EVAL_FILE).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def config_from_args(args: argparse.Namespace) -> BPEConfig:
    """Build the stable runtime configuration from parsed CLI options."""

    return BPEConfig(
        root=args.root,
        split=args.split,
        variant=args.variant,
        bpe_root=args.bpe_root,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        max_token_length=args.max_token_length,
        sample_limit=args.sample_limit,
        overwrite=args.overwrite,
        show_progress=args.show_progress,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Train semantic-only CodecBPE for a BiCodec speaker grid."
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--variant", default=SPEAKER_GRID_DEFAULT_VARIANT)
    parser.add_argument("--bpe-root", type=Path)
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--min-frequency", type=int, default=DEFAULT_MIN_FREQUENCY)
    parser.add_argument("--max-token-length", type=int, default=DEFAULT_MAX_TOKEN_LENGTH)
    parser.add_argument("--sample-limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--show-progress", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
