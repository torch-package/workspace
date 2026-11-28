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

``hotwords_table`` names a JSONL table keyed by store ``sample_id``.
``tokenize_with_hotwords()`` wraps that tokenized view in a read-time
``_HotwordView``: it is itself the map-style dataset, delegates
``output_dir``/``input_id`` to the tokenized view, and mounts each row's
``TextMeta.HOTWORDS``/``HOTWORD_POOL`` from its table entry. The base store
and its schema are never rewritten; rows without an entry stay unannotated.
"""

from __future__ import annotations

import json
import operator
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, cast

from anydataset.dataset import MapStyleABC, SampleIdentity
from anydataset.store import MaterializedViewAccess, MaterializedViewBinding
from anydataset.types import AudioView, Lang, Modality, Role, Sample, TextItem, TextMeta

from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets._tokenization import TokenizedView
from zhuyin.datasets._tokenization import staging_dir as tokenization_staging_dir
from zhuyin.env import asset_root

if TYPE_CHECKING:
    from anydataset import AnyDataset
    from anydataset.dataset.metadata import Metadata
    from anydataset.types import Schema


DEFAULT_SPLIT = "validation"
DEFAULT_SOURCE_LANG = Lang.ZH
DEFAULT_TARGET_LANG = Lang.EN
DEFAULT_DATASET_REVISION = "17c8c81e331e7a6929118121771a58c7ef7331d8"
_DISTRIBUTION_REPOSITORY = "fixie-ai/covost2"
_SOURCE_TEXT: tuple[Role, Modality] = (Role.SOURCE, Modality.TEXT)


@dataclass(frozen=True)
class CoVoST2:
    """Immutable CoVoST 2 logical resource."""

    split: str = DEFAULT_SPLIT
    source_lang: Lang | str = DEFAULT_SOURCE_LANG
    target_lang: Lang | str = DEFAULT_TARGET_LANG
    revision: str = DEFAULT_DATASET_REVISION
    hotwords_table: str | PathLike[str] | None = None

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

    def tokenize_with_hotwords(
        self,
        tokenizer: str,
        *,
        root: str | PathLike[str] | None = None,
    ) -> _HotwordView:
        """Derive the tokenized view with per-sample hotword glosses mounted read-time."""

        if self.hotwords_table is None:
            raise ValueError("CoVoST2 tokenize_with_hotwords requires hotwords_table.")
        return _HotwordView(
            self.tokenize(tokenizer, root=root),
            _load_hotword_table(self.hotwords_table),
        )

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


@dataclass(frozen=True)
class _HotwordRow:
    """Gloss entries and distractor pool recorded for one store ``sample_id``."""

    sample_id: str
    gloss: tuple[Mapping[str, Any], ...]
    pool: tuple[Mapping[str, Any], ...]


class _HotwordSource(Protocol):
    """Store surface the hotword view reads: map-style rows with stable identity."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Sample: ...

    def sample_id(self, index: int) -> str: ...

    @property
    def metadata(self) -> Metadata: ...


class _TokenizedStoreView(Protocol):
    """Tokenized view surface a hotword view wraps."""

    def load(self) -> MapStyleABC: ...

    @property
    def output_dir(self) -> Path: ...

    @property
    def input_id(self) -> str: ...


class _HotwordView(MapStyleABC):
    """Tokenized CoVoST 2 store with per-sample hotword glosses mounted read-time.

    The view is the dataset: the wrapped tokenized view opens on first access,
    ``output_dir``/``input_id`` are delegated to it, and a row's SOURCE
    transcript gains ``TextMeta.HOTWORDS``/``HOTWORD_POOL`` from its table entry.
    Rows without an entry are returned unchanged.
    """

    def __init__(self, view: _TokenizedStoreView, table: Mapping[str, _HotwordRow]) -> None:
        self._view = view
        self._table = table
        self._store: _HotwordSource | None = None
        self._closed = False

    @property
    def output_dir(self) -> Path:
        """Return the materialization root of the wrapped tokenized view."""

        return self._view.output_dir

    @property
    def input_id(self) -> str:
        """Return the logical source identity of the wrapped tokenized view."""

        return self._view.input_id

    def load(self) -> _HotwordView:
        """Open the wrapped store and return this view, which is the dataset."""

        self._open()
        return self

    def __len__(self) -> int:
        return len(self._open())

    def __getitem__(self, index: int) -> Sample:
        store = self._open()
        position = _position(store, index)
        return self._annotate(store, store[position], position)

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        store = self._open()
        positions = [_position(store, index) for index in indexes]
        fetch = getattr(store, "__getitems__", None)
        samples = (
            list(cast(Iterable[Sample], fetch(positions)))
            if callable(fetch)
            else [store[position] for position in positions]
        )
        return [
            self._annotate(store, sample, position)
            for position, sample in zip(positions, samples, strict=True)
        ]

    def sample_id(self, index: int) -> str:
        store = self._open()
        return store.sample_id(_position(store, index))

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        return tuple(self.sample_id(index) for index in indexes)

    @property
    def metadata(self) -> Metadata:
        """Return the wrapped store's facts; hotwords add no sample facts."""

        return self._open().metadata

    def close(self) -> None:
        """Release the wrapped store when it owns resources; later access fails."""

        store, self._store = self._store, None
        self._closed = True
        close = getattr(store, "close", None)
        if callable(close):
            close()

    def _open(self) -> _HotwordSource:
        if self._closed:
            raise RuntimeError("hotword view is closed.")
        if self._store is None:
            store = self._view.load()
            if not isinstance(store, SampleIdentity):
                raise TypeError("hotword tables require a tokenized store with sample identity.")
            self._store = store
        return self._store

    def _annotate(self, store: _HotwordSource, sample: Sample, position: int) -> Sample:
        row = self._table.get(store.sample_id(position))
        if row is None:
            return sample
        text = sample.get(_SOURCE_TEXT)
        if not isinstance(text, TextItem):
            raise TypeError(f"hotword sample {row.sample_id!r} has no SOURCE transcript.")
        meta = dict(text.meta)
        if row.gloss:
            meta[TextMeta.HOTWORDS] = row.gloss
        if row.pool:
            meta[TextMeta.HOTWORD_POOL] = row.pool
        return {**dict(sample), _SOURCE_TEXT: TextItem(views=text.views, meta=meta)}


def _position(store: _HotwordSource, index: int) -> int:
    """Normalize one possibly negative index into a store position."""

    return range(len(store))[operator.index(index)]


def _load_hotword_table(path: str | PathLike[str]) -> dict[str, _HotwordRow]:
    """Read one JSONL hotword table keyed by the tokenized store ``sample_id``.

    Each line is ``{"sample_id": ..., "gloss": [...], "pool": [...]}``. Both
    lists hold ``{"source_term", "target_term"}`` term pairs: ``gloss`` entries
    apply to the sample, ``pool`` entries are guaranteed no-hit distractors. A
    missing or empty list means "none" for that sample.
    """

    if not isinstance(path, (str, PathLike)):
        raise TypeError("CoVoST2 hotwords_table must be a filesystem path.")
    source = Path(path).expanduser()
    table: dict[str, _HotwordRow] = {}
    with source.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            where = f"{source}:{number}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{where}: hotword table row is not valid JSON.") from error
            row = _hotword_row(record, where=where)
            if row.sample_id in table:
                raise ValueError(f"{where}: duplicate hotword table sample_id {row.sample_id!r}.")
            table[row.sample_id] = row
    return table


def _hotword_row(record: object, *, where: str) -> _HotwordRow:
    if not isinstance(record, dict):
        raise TypeError(f"{where}: hotword table row must be a JSON object.")
    sample_id = record.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError(f"{where}: hotword table row needs a non-empty sample_id.")
    return _HotwordRow(
        sample_id,
        _term_pairs(record.get("gloss"), name="gloss", where=where),
        _term_pairs(record.get("pool"), name="pool", where=where),
    )


def _term_pairs(value: object, *, name: str, where: str) -> tuple[Mapping[str, Any], ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise TypeError(f"{where}: hotword table {name} must be a list of term pairs.")
    pairs: list[Mapping[str, Any]] = []
    for entry in value:
        if not isinstance(entry, dict):
            raise TypeError(f"{where}: hotword table {name} entries must be JSON objects.")
        source_term = entry.get("source_term")
        target_term = entry.get("target_term")
        if (
            not isinstance(source_term, str)
            or not source_term.strip()
            or not isinstance(target_term, str)
            or not target_term.strip()
        ):
            raise ValueError(
                f"{where}: hotword table {name} entries need non-empty "
                "source_term and target_term."
            )
        pairs.append(MappingProxyType(entry))
    return tuple(pairs)


__all__ = [
    "CoVoST2",
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_SOURCE_LANG",
    "DEFAULT_SPLIT",
    "DEFAULT_TARGET_LANG",
]
