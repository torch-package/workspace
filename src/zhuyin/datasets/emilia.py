"""Provide the upstream Emilia multilingual speech resource.

``Emilia`` exposes logical split, language, edition, and revision selection
while the AnyDataset preset owns the official distribution, WebDataset shard
mapping, and canonical audio/text row mapping. ``load()`` only constructs the
lazy dataset; source preparation starts on first length, index, or iteration
access and may require Hugging Face access to the gated upstream repository.
``tokenize()`` derives a resumable audio-token view bound to the same logical
resource.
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
from zhuyin.env import datasets_home, dynamic_home

if TYPE_CHECKING:
    from anydataset import AnyDataset
    from anydataset.types import Schema


DEFAULT_SPLIT = "train"
DEFAULT_SUBSET = "all"
_DISTRIBUTION_REPOSITORY = "amphion/Emilia-Dataset"
_TOKENIZED_DATASET_NAME = "emilia_tokenized"


@dataclass(frozen=True)
class Emilia:
    """Immutable Emilia logical resource."""

    split: str = DEFAULT_SPLIT
    language: Lang | str | None = None
    subset: str = DEFAULT_SUBSET
    revision: str | None = None

    def load(self) -> AnyDataset:
        """Construct the lazy canonical dataset from the official distribution."""

        from anydataset import AnyDataset, Preset

        return AnyDataset.preset(
            Preset.EMILIA,
            split=self.split,
            language=self.language,
            subset=self.subset,
            repository=_DISTRIBUTION_REPOSITORY,
            revision=self.revision,
        )

    def tokenize(
        self,
        tokenizer: str,
        *,
        root: str | PathLike[str] | None = None,
    ) -> TokenizedView["Emilia"]:
        """Derive one resumable audio-token view from the English source."""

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
            raise TypeError("Emilia tokenizer output must be an AudioView.")
        relative = Path(_TOKENIZED_DATASET_NAME) / tokenizer / self.language_name / self.split
        output_dir = (
            Path(root).expanduser()
            if root is not None
            else datasets_home() / relative
        )
        source = _EmiliaFactory(self).resolve()
        return MaterializedViewBinding(
            output_dir=output_dir,
            access=MaterializedViewAccess.READ,
            staging_dir=tokenization_staging_dir(
                dynamic_home() / "anydataset" / "materialize" / relative,
                custom_root=root,
            ),
            split=self.split,
            dataset_id=f"{self.subset}-{self.language_name}-{self.split}",
            dataset_factory=source.factory,
            input_id=source.input_id,
            provider_id=descriptor.provider_id,
            output=output,
            keep_schema=_keep_schema(),
            schema=_schema(output),
        )

    @property
    def language_name(self) -> str:
        """Return the stable language path component used by the view."""

        language = self.language
        if language is None:
            return "all"
        return language.value if isinstance(language, Lang) else language


@dataclass(frozen=True)
class _ResolvedEmilia:
    factory: "_EmiliaFactory"
    input_id: str


@dataclass(frozen=True)
class _EmiliaFactory:
    resource: Emilia

    def resolve(self) -> _ResolvedEmilia:
        dataset = self()
        return _ResolvedEmilia(self, dataset.spec.id)

    def __call__(self) -> AnyDataset:
        return self.resource.load()


def _keep_schema() -> Schema:
    from anydataset.types import TextMeta, TextReq, TextView

    return {
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset({TextMeta.LANG}),
        )
    }


def _schema(output: AudioView) -> Schema:
    from anydataset.types import AudioMeta, AudioReq, TextMeta, TextReq, TextView

    return {
        (Role.DEFAULT, Modality.AUDIO): AudioReq(
            views=frozenset({output}),
            meta=frozenset({AudioMeta.DURATION, AudioMeta.SPEAKER_ID}),
        ),
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset({TextMeta.LANG}),
        ),
    }


__all__ = [
    "DEFAULT_SPLIT",
    "DEFAULT_SUBSET",
    "Emilia",
]
