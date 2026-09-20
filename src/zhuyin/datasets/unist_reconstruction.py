"""Independent UniST BiCodec reconstruction and downstream token views.

The canonical UniST resource stores BiCodec codes.  This module exposes the
decoded waveform as its own append-only materialized resource, so a downstream
GLM4 tokenizer can consume committed waveform fragments while reconstruction is
still running.  The public shape intentionally mirrors WMT19's
``translation.synthesize(...).tokenize(...)`` chain.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from anydataset.dataset import MapStyleABC
from anydataset.store import (
    MaterializationStatus,
    MaterializedSampleBinding,
    MaterializedViewAccess,
    MaterializedViewBinding,
    ViewMaterializationOptions,
)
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

from zhuyin._model_factories import bicodec_detokenizer
from zhuyin.datasets._tokenization import TokenizedView, staging_dir
from zhuyin.datasets.unist import UniST
from zhuyin.env import asset_root
from zhuyin.models import BICODEC

if TYPE_CHECKING:
    from .unist_glm4_fe import UniSTGLM4InputFeatures
    from .unist_pre_vq import UniSTPreVQTargets

_SAMPLE_RATE = 16_000
_ROLES = (Role.SOURCE, Role.TARGET)
_DATASET_ID = "unist-bicodec-waveform-v1"
_PROVIDER_ID = "unist-bicodec-detokenizer-v1"
_TOKEN_DATASET_ID = "unist-bicodec-reconstruction-token-v1"


@dataclass(frozen=True)
class UniSTSourceFactory:
    """Reopen one pinned lazy UniST source for materializer workers."""

    split: str
    revision: str

    def __call__(self) -> MapStyleABC:
        return UniST(split=self.split, revision=self.revision).load()


@dataclass
class UniSTBicodecWaveformProvider:
    """Decode paired BiCodec views in true batches.

    The provider deliberately returns waveforms on ``device``.  AnyDataset's
    waveform writer detaches and copies them to CPU in its background writer
    thread, so the decode worker can keep the GPU busy while persistence is in
    flight.
    """

    output = AudioView.WAVEFORM
    device: str
    _detokenizer: Any = None

    def __post_init__(self) -> None:
        if self._detokenizer is None:
            self._detokenizer = bicodec_detokenizer(self.device)

    @torch.inference_mode()
    def __call__(self, sample: Sample) -> Sample:
        return self.call_batch((sample,))[0]

    @torch.inference_mode()
    def call_batch(self, samples: Sequence[Sample]) -> Sequence[Sample]:
        if not samples:
            return ()
        outputs: list[dict[tuple[Role, Modality], object]] = [{} for _ in samples]
        for role in _ROLES:
            audios = tuple(cast(AudioItem, sample[role, Modality.AUDIO]) for sample in samples)
            waveforms = self._decode_batch(audios)
            for output, waveform in zip(outputs, waveforms, strict=True):
                output[role, Modality.AUDIO] = AudioItem(
                    views={AudioView.WAVEFORM: (waveform, _SAMPLE_RATE)},
                    meta={},
                )
        return tuple(cast("Sample", output) for output in outputs)

    def _decode_batch(self, audios: Sequence[AudioItem]) -> tuple[torch.Tensor, ...]:
        code_batches = tuple(_bicodec_codes(audio) for audio in audios)
        semantic_lengths = tuple(codes["semantic"].shape[-1] for codes in code_batches)
        max_semantic_length = max(semantic_lengths)
        semantic = torch.cat(
            tuple(
                torch.nn.functional.pad(
                    codes["semantic"],
                    (0, max_semantic_length - codes["semantic"].shape[-1]),
                    value=0,
                )
                for codes in code_batches
            ),
            dim=0,
        )
        global_codes = torch.cat(
            tuple(codes["global"] for codes in code_batches),
            dim=0,
        )
        waveform = self._detokenizer.detokenize({"semantic": semantic, "global": global_codes})
        if (
            not isinstance(waveform, torch.Tensor)
            or waveform.ndim != 3
            or waveform.shape[0] != len(audios)
            or waveform.shape[1] != 1
        ):
            raise ValueError("BiCodec detokenizer must return waveform [batch, 1, time].")
        hop_length = _latent_hop_length(self._detokenizer)
        return tuple(
            waveform[index, :, : semantic_length * hop_length].detach()
            for index, semantic_length in enumerate(semantic_lengths)
        )


@dataclass(frozen=True)
class UniSTDecodedWaveform:
    """Growing waveform resource derived independently from one UniST source."""

    source: UniST
    root: Path | None = None

    @property
    def output_dir(self) -> Path:
        if self.root is not None:
            return self.root
        return self._resource_root() / "bicodec_waveform" / self.source.split

    @property
    def input_id(self) -> str:
        return (
            f"{_DATASET_ID}:{self.source.revision}:{self.source.split}:bicodec={BICODEC.revision}"
        )

    def load(self) -> MapStyleABC:
        """Open the fixed committed waveform prefix visible now."""

        return self._binding(MaterializedViewAccess.READ).open()

    def open_live(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> MapStyleABC:
        """Open a reader that follows newly committed waveform fragments."""

        return self._binding(MaterializedViewAccess.READ).open_live(
            timeout=timeout,
            poll_interval=poll_interval,
        )

    def status(self) -> MaterializationStatus:
        """Inspect committed waveform coverage without loading BiCodec."""

        return self._binding(MaterializedViewAccess.READ).status()

    def produce(
        self,
        *,
        device: str | Sequence[str] = "auto",
        max_new_samples: int | None = None,
        max_shard_samples: int = 100_000,
        batch_size: int = 1,
        commit_samples: int | None = 1_024,
        num_workers: int = 0,
        prefetch_factor: int | None = None,
        write_workers: int = 1,
        write_prefetch: int | None = None,
    ) -> MaterializationStatus:
        """Materialize one resumable waveform prefix."""

        options = ViewMaterializationOptions(
            max_shard_samples=max_shard_samples,
            batch_size=batch_size,
            fragment_samples=commit_samples,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
        )
        binding = self._binding(
            MaterializedViewAccess.WRITE,
            provider_factory=UniSTBicodecWaveformProvider,
        )
        return binding.produce(options, device=device, max_new_samples=max_new_samples)

    def tokenize(
        self,
        tokenizer: str = "glm4",
        *,
        root: str | PathLike[str] | None = None,
    ) -> TokenizedView[UniSTDecodedWaveform]:
        """Derive an independent tokenizer view from the growing waveforms."""

        canonical = None if root is None else Path(root).expanduser()
        return TokenizedView(self, tokenizer, canonical)

    def pre_vq(
        self,
        *,
        role: Role = Role.SOURCE,
        root: str | PathLike[str] | None = None,
        feature_dtype: str = "float32",
    ) -> UniSTPreVQTargets:
        """Derive reconstructed-waveform GLM encoder targets before VQ.

        Unlike :meth:`tokenize`, this continuous feature resource uses its own
        append-only sharded artifact contract and is resolved downstream by
        inherited ``sample_id`` rather than an ``AudioView``.
        """

        from .unist_pre_vq import UniSTPreVQTargets

        canonical = None if root is None else Path(root).expanduser()
        return UniSTPreVQTargets(
            self,
            role=role,
            root=canonical,
            feature_dtype=feature_dtype,
        )

    def glm4_input_features(
        self,
        *,
        role: Role = Role.SOURCE,
        root: str | PathLike[str] | None = None,
        feature_dtype: str = "float32",
    ) -> UniSTGLM4InputFeatures:
        """Derive Whisper input_features from the growing waveform prefix."""

        from .unist_glm4_fe import UniSTGLM4InputFeatures

        canonical = None if root is None else Path(root).expanduser()
        return UniSTGLM4InputFeatures(
            self,
            role=role,
            root=canonical,
            feature_dtype=feature_dtype,
        )

    def _tokenization_binding(
        self,
        tokenizer: str,
        *,
        root: str | Path | None = None,
    ) -> MaterializedViewBinding:
        from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding

        descriptor = audio_tokenizer_binding(tokenizer)
        output_dir = self._token_output_dir(
            descriptor.preset,
            None if root is None else Path(root).expanduser(),
        )
        staging_base = asset_root("unist/reconstructed/staging")
        return MaterializedViewBinding(
            output_dir=output_dir,
            access=MaterializedViewAccess.READ,
            dataset_factory=self._waveform_factory(),
            staging_dir=staging_dir(staging_base, custom_root=output_dir),
            split=self.source.split,
            dataset_id=f"{_TOKEN_DATASET_ID}:{self.source.split}",
            input_id=self.input_id,
            provider_id=descriptor.provider_id,
            output=descriptor.output,
            keep_schema=_text_schema(),
            schema=_token_schema(descriptor.output),
        )

    def _waveform_factory(self) -> _WaveformFactory:
        return _WaveformFactory(self._binding(MaterializedViewAccess.READ))

    def _token_output_dir(self, tokenizer: str, root: Path | None) -> Path:
        if root is not None:
            return root
        return self._resource_root() / "tokenizer" / tokenizer / self.source.split

    def _resource_root(self) -> Path:
        return asset_root("unist/reconstructed") / self.source.revision

    def _binding(
        self,
        access: MaterializedViewAccess,
        *,
        provider_factory: Any | None = None,
    ) -> MaterializedSampleBinding:
        return MaterializedSampleBinding(
            output_dir=self.output_dir,
            access=access,
            dataset_factory=UniSTSourceFactory(self.source.split, self.source.revision),
            staging_dir=(
                staging_dir(
                    asset_root("unist/reconstructed/staging") / self.source.revision / "waveform",
                    custom_root=self.output_dir,
                )
            ),
            split=self.source.split,
            dataset_id=f"{_DATASET_ID}:{self.source.split}",
            input_id=self.input_id,
            provider_id=_PROVIDER_ID,
            output=AudioView.WAVEFORM,
            provider_factory=provider_factory,
            keep_schema=_text_schema(),
            schema=_waveform_schema(),
        )


@dataclass(frozen=True)
class _WaveformFactory:
    binding: MaterializedSampleBinding

    def __call__(self) -> MapStyleABC:
        return self.binding.open()


def _bicodec_codes(audio: AudioItem) -> dict[str, torch.Tensor]:
    value = audio.views.get(AudioView.BICODEC)
    if not isinstance(value, Mapping) or set(value) != {"semantic", "global"}:
        raise ValueError("UniST audio item must contain a semantic/global BiCodec view.")
    result: dict[str, torch.Tensor] = {}
    for name in ("semantic", "global"):
        codes = value[name]
        if not isinstance(codes, torch.Tensor) or codes.ndim != 2 or codes.shape[1] != 1:
            raise ValueError(f"UniST BiCodec {name} codes must have shape [unit, 1].")
        result[name] = codes[:, 0].reshape(1, -1)
    return result


def _latent_hop_length(detokenizer: Any) -> int:
    codec = getattr(detokenizer, "codec", None)
    config = getattr(codec, "config", None)
    value = config.get("latent_hop_length") if isinstance(config, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            "BiCodec detokenizer must expose a positive latent_hop_length in codec.config."
        )
    return value


def _text_schema() -> dict[tuple[Role, Modality], TextReq]:
    return {
        (role, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset({TextMeta.LANG}),
        )
        for role in _ROLES
    }


def _waveform_schema() -> Schema:
    return {
        **{
            (role, Modality.AUDIO): AudioReq(
                views=frozenset({AudioView.WAVEFORM}),
                meta=frozenset(),
            )
            for role in _ROLES
        },
        **_text_schema(),
    }


def _token_schema(output: AudioView) -> Schema:
    return {
        **{
            (role, Modality.AUDIO): AudioReq(
                views=frozenset({output}),
                meta=frozenset(),
            )
            for role in _ROLES
        },
        **_text_schema(),
    }


__all__ = [
    "UniSTBicodecWaveformProvider",
    "UniSTDecodedWaveform",
]
