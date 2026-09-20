"""Provide a pinned CoVoST 2 speech-to-text translation resource.

``CoVoST2`` fixes the automatically loadable distribution and revision while
the AnyDataset preset owns released directions, upstream configuration aliases,
split validation, and canonical row mapping. ``load()`` only constructs the
lazy dataset; source preparation starts on first length, index, or iteration
access.

``tokenize()`` derives a resumable BiCodec/GLM4/LongCat audio-token view over
the SOURCE waveform while keeping SOURCE and TARGET text. The tokenized store
and its staging resolve through the ``covost2/tokenized`` asset declarations
(``<static>/datasets/covost2_tokenized/<tokenizer>/<config>/<split>``); staging
defaults to the static home because the US dynamic mount is quota-constrained,
and a roomy location overrides that entry.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

from anydataset.store import MaterializedViewAccess, MaterializedViewBinding
from anydataset.types import AudioView, Lang, Modality, Role

from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets._tokenization import TokenizedView
from zhuyin.datasets._tokenization import staging_dir as tokenization_staging_dir
from zhuyin.env import asset_root

if TYPE_CHECKING:
    from anydataset import AnyDataset
    from anydataset.types import Schema


DEFAULT_SPLIT = "validation"
DEFAULT_SOURCE_LANG = Lang.ZH
DEFAULT_TARGET_LANG = Lang.EN
DEFAULT_DATASET_REVISION = "17c8c81e331e7a6929118121771a58c7ef7331d8"
_DISTRIBUTION_REPOSITORY = "fixie-ai/covost2"


@dataclass(frozen=True)
class CoVoST2:
    """Immutable CoVoST 2 logical resource."""

    split: str = DEFAULT_SPLIT
    source_lang: Lang | str = DEFAULT_SOURCE_LANG
    target_lang: Lang | str = DEFAULT_TARGET_LANG
    revision: str = DEFAULT_DATASET_REVISION

    def load(self) -> AnyDataset:
        """Construct the pinned lazy canonical dataset."""

        from anydataset import AnyDataset, Preset

        return AnyDataset.preset(
            Preset.COVOST2,
            split=self.split,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            repository=_DISTRIBUTION_REPOSITORY,
            revision=self.revision,
        )

    def tokenize(
        self,
        tokenizer: str,
        *,
        root: str | PathLike[str] | None = None,
    ) -> TokenizedView[CoVoST2]:
        """Derive one resumable audio-token view from the SOURCE waveform."""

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
            raise TypeError("CoVoST2 tokenizer output must be an AudioView.")
        config_name = self.config_name
        relative = Path(tokenizer) / config_name / self.split
        output_dir = (
            Path(root).expanduser()
            if root is not None
            else asset_root("covost2/tokenized") / relative
        )
        source = _CoVoST2Factory(self).resolve()
        return MaterializedViewBinding(
            output_dir=output_dir,
            access=MaterializedViewAccess.READ,
            # US DYNAMIC_HOME (/share5) is quota-constrained; durable outputs and
            # staging both live under the static home; a roomy dynamic home overrides the
            # staging declaration instead.
            staging_dir=tokenization_staging_dir(
                asset_root("covost2/tokenized/staging") / relative,
                custom_root=root,
            ),
            split=self.split,
            dataset_id=f"{config_name}-{self.split}",
            dataset_factory=source.factory,
            input_id=source.input_id,
            provider_id=descriptor.provider_id,
            output=output,
            keep_schema=_keep_schema(),
            schema=_schema(output),
        )

    @property
    def config_name(self) -> str:
        """Return the Hub config alias used by the tokenized store path."""

        from anydataset.presets.covost2 import create_spec

        options = create_spec(
            self.split,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            repository=_DISTRIBUTION_REPOSITORY,
            revision=self.revision,
        ).load_options
        config_name = options.get("config_name")
        if not isinstance(config_name, str) or not config_name:
            raise RuntimeError("CoVoST2 tokenization requires a Hub config_name.")
        return config_name


@dataclass(frozen=True)
class _ResolvedCoVoST2:
    factory: _CoVoST2Factory
    input_id: str


@dataclass(frozen=True)
class _CoVoST2Factory:
    resource: CoVoST2

    def resolve(self) -> _ResolvedCoVoST2:
        dataset = self()
        return _ResolvedCoVoST2(self, dataset.spec.id)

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
            meta=frozenset({AudioMeta.DURATION, AudioMeta.SPEAKER_ID}),
        ),
        (Role.SOURCE, Modality.TEXT): text,
        (Role.TARGET, Modality.TEXT): text,
    }


__all__ = [
    "CoVoST2",
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_SOURCE_LANG",
    "DEFAULT_SPLIT",
    "DEFAULT_TARGET_LANG",
]
