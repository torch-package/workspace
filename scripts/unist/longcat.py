"""Materialize the UniST BiCodec source as a LongCat token store.

The UniST source contains canonical BiCodec semantic/global token views rather
than waveforms. This workflow decodes both source and target audio roles with
BiCodec, encodes the resulting 16 kHz waveforms with LongCat, and preserves
the paired text items through AnyDataset's resumable ``SampleMaterializer``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from anydataset.dataset import MapStyleABC
from anydataset.store import MaterializationStatus
from anydataset.store.materialize.materializer import SampleMaterializer
from anydataset.types import (
    AudioItem,
    AudioReq,
    AudioView,
    Modality,
    Role,
    Sample,
    Schema,
    TextMeta,
    TextReq,
    TextView,
)

from scripts._audio_tokenizers import audio_tokenizer_factory
from zhuyin.datasets.unist import DEFAULT_DATASET_REVISION, UniST
from zhuyin.env import datasets_home
from zhuyin.models import BICODEC

_DATASET_ID = "unist-longcat-v1"
_PROVIDER_ID = "unist-bicodec-decode-longcat-v1"
_DEFAULT_OUTPUT = Path("unist_tokenized") / "longcat"
_SAMPLE_RATE = 16_000
_ROLES = (Role.SOURCE, Role.TARGET)


@dataclass(frozen=True)
class UniSTSourceFactory:
    """Reopen one pinned lazy UniST source for materializer workers."""

    split: str
    revision: str | None

    def __call__(self) -> MapStyleABC:
        return UniST(
            split=self.split,
            revision=self.revision or DEFAULT_DATASET_REVISION,
        ).load()


@dataclass
class UniSTLongCatProvider:
    """Decode UniST BiCodec views and return paired LongCat audio items."""

    output = AudioView.LONGCAT
    device: str
    _detokenizer: Any = None
    _tokenizer: Any = None

    def __post_init__(self) -> None:
        if self._detokenizer is None:
            self._detokenizer = _load_bicodec_detokenizer(self.device)
        if self._tokenizer is None:
            self._tokenizer = audio_tokenizer_factory("longcat")(self.device)

    @torch.inference_mode()
    def __call__(self, sample: Sample) -> Sample:
        result: Sample = {}
        for role in _ROLES:
            audio = cast(AudioItem, sample[role, Modality.AUDIO])
            codes = _bicodec_codes(audio)
            waveform = self._detokenizer.detokenize(codes)
            if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3:
                raise ValueError(
                    "BiCodec detokenizer must return waveform [batch, channel, time]."
                )
            if waveform.shape[0] != 1 or waveform.shape[1] != 1:
                raise ValueError(
                    "UniST BiCodec decode must return one mono waveform per role."
                )
            value = self._tokenizer(
                {AudioView.WAVEFORM: (waveform[0], _SAMPLE_RATE)}
            )
            result[role, Modality.AUDIO] = AudioItem(
                views={AudioView.LONGCAT: value},
                meta={},
            )
        return result


def _load_bicodec_detokenizer(device: str) -> Any:
    from anytrain.audio.codec import audio_backend_identity, audio_spec
    from anytrain.audio.codec.bicodec.codec import BiCodec
    from anytrain.audio.codec.bicodec.detokenizer import represent_detokenizer

    source = BICODEC.ensure(local_files_only=True)
    backend = BiCodec.from_pretrained(
        model_dir=source,
        revision=BICODEC.revision,
        device=device,
        local_files_only=True,
    )
    return represent_detokenizer(
        backend,
        audio_spec("bicodec"),
        audio_backend_identity("bicodec"),
    )


def _bicodec_codes(audio: AudioItem) -> dict[str, torch.Tensor]:
    value = audio.views.get(AudioView.BICODEC)
    if not isinstance(value, Mapping) or set(value) != {"semantic", "global"}:
        raise ValueError("UniST audio item must contain a semantic/global BiCodec view.")
    result: dict[str, torch.Tensor] = {}
    for name in ("semantic", "global"):
        codes = value[name]
        if not isinstance(codes, torch.Tensor) or codes.ndim != 2:
            raise ValueError(f"UniST BiCodec {name} codes must have shape [unit, 1].")
        if codes.shape[1] != 1:
            raise ValueError(f"UniST BiCodec {name} codes must have one codebook column.")
        result[name] = codes[:, 0].reshape(1, -1)
    return result


def _text_schema() -> dict[tuple[Role, Modality], TextReq]:
    return {
        (role, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset({TextMeta.LANG}),
        )
        for role in _ROLES
    }


def _schema() -> Schema:
    return {
        **{
            (role, Modality.AUDIO): AudioReq(
                views=frozenset({AudioView.LONGCAT}),
                meta=frozenset(),
            )
            for role in _ROLES
        },
        **_text_schema(),
    }


@dataclass(frozen=True)
class Config:
    split: str
    revision: str | None
    output_root: Path
    device: str
    max_shard_samples: int
    batch_size: int
    commit_samples: int
    max_new_samples: int | None
    finalize: bool


def run(config: Config) -> dict[str, object]:
    """Run one resumable UniST LongCat materialization step."""

    if config.batch_size != 1:
        raise ValueError("UniST BiCodec decode to LongCat currently requires batch_size=1.")
    revision = config.revision or DEFAULT_DATASET_REVISION
    source_factory = UniSTSourceFactory(config.split, revision)
    input_id = f"cmots-UniST:{revision}:{config.split}"
    materializer = SampleMaterializer(
        config.output_root,
        split=config.split,
        dataset_id=f"{_DATASET_ID}:{config.split}",
        input_id=input_id,
        provider_id=_PROVIDER_ID,
        output=AudioView.LONGCAT,
        keep_schema=_text_schema(),
        schema=_schema(),
        max_shard_samples=config.max_shard_samples,
        batch_size=config.batch_size,
        fragment_samples=config.commit_samples,
        num_workers=0,
        write_workers=1,
    )
    result = materializer.write(
        dataset_factory=source_factory,
        provider_factory=UniSTLongCatProvider,
        devices=config.device,
        max_new_samples=config.max_new_samples,
        finalize=config.finalize,
    )
    if not isinstance(result, MaterializationStatus):
        raise TypeError(f"Unexpected materializer result: {type(result).__name__}.")
    return cast(dict[str, object], result.to_dict())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--revision",
        help="Optional HF revision; omit to reuse the prepared AnyDataset cache.",
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-shard-samples", type=_positive_int, default=100_000)
    parser.add_argument("--batch-size", type=_positive_int, default=1)
    parser.add_argument("--commit-samples", type=_positive_int, default=64)
    parser.add_argument("--max-new-samples", type=_positive_int)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Materialize only --max-new-samples and leave the store unsealed.",
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> Config:
    output_root = args.output_root
    if output_root is None:
        output_root = datasets_home() / _DEFAULT_OUTPUT / args.split
    max_new_samples = args.max_new_samples
    if args.smoke and max_new_samples is None:
        max_new_samples = 128
    if not args.smoke and max_new_samples is not None:
        raise ValueError("--max-new-samples requires --smoke.")
    return Config(
        split=args.split,
        revision=args.revision,
        output_root=output_root.expanduser().resolve(),
        device=args.device,
        max_shard_samples=args.max_shard_samples,
        batch_size=args.batch_size,
        commit_samples=args.commit_samples,
        max_new_samples=max_new_samples,
        finalize=not args.smoke,
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    started = time.monotonic()
    result = run(config_from_args(parse_args(argv)))
    result["elapsed_seconds"] = time.monotonic() - started
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
