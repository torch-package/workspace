"""Provide a pinned Seed-TTS Eval resource.

``SeedTTS`` fixes the automatically loadable Hub distribution and revision while
the AnyDataset preset owns official split validation and canonical row mapping.
``load()`` only constructs the lazy dataset; source preparation starts on first
length, index, or iteration access.

``tokenize()`` derives a resumable BiCodec/GLM4/LongCat audio-token view over
the SOURCE prompt waveform while keeping SOURCE and TARGET text. Tokenized
stores live under the ``seed_tts/tokenized`` asset declaration
(``<static>/datasets/seed_tts_tokenized/<tokenizer>/<split>``); staging uses the
``seed_tts/tokenized/staging`` declaration so durable
work stays on the location's writable static mount.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

from anydataset.store import MaterializedViewAccess, MaterializedViewBinding
from anydataset.types import AudioView, Modality, Role

from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets._tokenization import TokenizedView
from zhuyin.datasets._tokenization import staging_dir as tokenization_staging_dir
from zhuyin.env import asset_root

if TYPE_CHECKING:
    from anydataset import AnyDataset
    from anydataset.types import Schema


DEFAULT_SPLIT = "test_zh"
DEFAULT_DATASET_REVISION = "6472b794fa8475affa9bf19f6561cc752a58d94c"
_DISTRIBUTION_REPOSITORY = "yuekai/seed_tts"


@dataclass(frozen=True)
class SeedTTS:
    """Immutable Seed-TTS Eval logical resource."""

    split: str = DEFAULT_SPLIT
    revision: str = DEFAULT_DATASET_REVISION

    def load(self) -> AnyDataset:
        """Construct the pinned lazy canonical dataset."""

        from anydataset import AnyDataset, Preset

        return AnyDataset.preset(
            Preset.SEED_TTS,
            split=self.split,
            repository=_DISTRIBUTION_REPOSITORY,
            revision=self.revision,
        )

    def tokenize(
        self,
        tokenizer: str,
        *,
        root: str | PathLike[str] | None = None,
    ) -> TokenizedView[SeedTTS]:
        """Derive one resumable audio-token view from the SOURCE prompt waveform."""

        return TokenizedView(self, tokenizer, None if root is None else Path(root))

    def _tokenization_binding(
        self,
        tokenizer: str,
        *,
        root: str | Path | None = None,
    ) -> MaterializedViewBinding:
        descriptor = audio_tokenizer_binding(tokenizer)
        output = descriptor.output
        if not isinstance(output, AudioView):
            raise TypeError("SeedTTS tokenizer output must be an AudioView.")
        relative = Path(tokenizer) / self.split
        output_dir = (
            Path(root).expanduser()
            if root is not None
            else asset_root("seed_tts/tokenized") / relative
        )
        source = _SeedTTSFactory(self).resolve()
        return MaterializedViewBinding(
            output_dir=output_dir,
            access=MaterializedViewAccess.READ,
            # US DYNAMIC_HOME (/share5) is quota-constrained; durable outputs and
            # staging both live under the static home; a roomy dynamic home overrides the
            # staging declaration instead.
            staging_dir=tokenization_staging_dir(
                asset_root("seed_tts/tokenized/staging") / relative,
                custom_root=root,
            ),
            split=self.split,
            dataset_id=f"seed-tts-{self.split}",
            dataset_factory=source.factory,
            input_id=source.input_id,
            provider_id=descriptor.provider_id,
            output=output,
            keep_schema=_keep_schema(),
            schema=_schema(output),
        )


@dataclass(frozen=True)
class _ResolvedSeedTTS:
    factory: _SeedTTSFactory
    input_id: str


@dataclass(frozen=True)
class _SeedTTSFactory:
    resource: SeedTTS

    def resolve(self) -> _ResolvedSeedTTS:
        dataset = self()
        return _ResolvedSeedTTS(self, dataset.spec.id)

    def __call__(self) -> AnyDataset:
        return self.resource.load()


def _keep_schema() -> Schema:
    from anydataset.types import TextMeta, TextReq, TextView

    text = TextReq(
        views=frozenset({TextView.TEXT}),
        meta=frozenset({TextMeta.LANG}),
    )
    return {
        (Role.SOURCE, Modality.TEXT): text,
        (Role.TARGET, Modality.TEXT): text,
    }


def _schema(output: AudioView) -> Schema:
    from anydataset.types import AudioMeta, AudioReq, TextMeta, TextReq, TextView

    text = TextReq(
        views=frozenset({TextView.TEXT}),
        meta=frozenset({TextMeta.LANG}),
    )
    return {
        (Role.SOURCE, Modality.AUDIO): AudioReq(
            views=frozenset({output}),
            meta=frozenset({AudioMeta.DURATION}),
        ),
        (Role.SOURCE, Modality.TEXT): text,
        (Role.TARGET, Modality.TEXT): text,
    }


__all__ = [
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_SPLIT",
    "SeedTTS",
]
