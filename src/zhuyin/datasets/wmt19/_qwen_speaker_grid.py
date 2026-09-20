"""Load waveform and tokenizer views of prepared Qwen TTS speaker grids."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum, auto
from os import PathLike
from pathlib import Path
from typing import Any, cast

from anydataset import AnyDataset
from anydataset.dataset import (
    AudioWaveformView,
    MapStyleABC,
    OrderedIndexView,
    SpeechGridView,
)
from anydataset.dataset.speaker import TextRef
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Lang,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)

from zhuyin.datasets.wmt19._qwen_tts_resource import (
    SpeakerGridRow,
    load_speaker_grid_manifest,
    speaker_grid_resource,
    speaker_grid_root,
)


class SpeakerGridTokenizer(StrEnum):
    """Audio-tokenizer view stored over a Qwen TTS speaker grid."""

    BICODEC = auto()
    DAC = auto()
    GLM4 = auto()
    LONGCAT = auto()


@dataclass(frozen=True)
class QwenSpeakerGrid:
    """Deferred Qwen TTS speaker-grid view.

    The view captures path, tokenizer, language and optional grid-selection options.
    Call load() to open the physical store. Grid selections are independent of
    WMT19 source-filter revisions and are bound to this exact physical grid.
    """

    root: str | PathLike[str] | None
    tokenizer: SpeakerGridTokenizer | None
    split: str
    text_ref: TextRef
    audio_ref: tuple[Role, Modality]
    source_lang: Lang
    target_lang: Lang
    filter_revision: str | None = None

    def filter(self, revision: str | None) -> QwenSpeakerGrid:
        """Bind an immutable grid source-selection revision, or None for all sources."""

        if revision is not None and (not isinstance(revision, str) or not revision):
            raise TypeError("Qwen TTS grid filter revision must be a non-empty str or None.")
        return replace(self, filter_revision=revision)

    def load(self) -> LoadedQwenSpeakerGrid:
        """Open the selected waveform or tokenizer speaker grid."""

        root = _root_for_tokenizer(self.root, self.tokenizer)
        grid = _grid(
            root=root,
            split=self.split,
            text_ref=self.text_ref,
            audio_ref=self.audio_ref,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            audio_view=speaker_grid_resource(
                None if self.tokenizer is None else self.tokenizer.value
            ).audio_view,
        )
        if self.filter_revision is None:
            return grid
        from zhuyin.datasets.wmt19._qwen_tts_selection import apply

        return apply(
            grid,
            root=root,
            revision=self.filter_revision,
            split=self.split,
        )


def qwen_speaker_grid(
    *,
    root: str | PathLike[str] | None = None,
    tokenizer: SpeakerGridTokenizer | str | None = None,
    split: str = "train",
    text_ref: TextRef = (Role.DEFAULT, Modality.TEXT),
    audio_ref: tuple[Role, Modality] = (Role.DEFAULT, Modality.AUDIO),
    source_lang: Lang | str = Lang.ZH,
    target_lang: Lang | str = Lang.EN,
) -> QwenSpeakerGrid:
    """Select one prepared Qwen TTS speaker grid.

    tokenizer=None selects the waveform store. Passing "longcat", "bicodec",
    "dac", or "glm4" selects the corresponding token-view sibling store while preserving
    the same source × text × speaker grid contract. Call .load() to open it.
    """

    return QwenSpeakerGrid(
        root=root,
        tokenizer=None if tokenizer is None else SpeakerGridTokenizer(tokenizer),
        split=split,
        text_ref=text_ref,
        audio_ref=audio_ref,
        source_lang=Lang(source_lang),
        target_lang=Lang(target_lang),
    )


def _grid(
    *,
    root: str | PathLike[str],
    split: str,
    text_ref: TextRef,
    audio_ref: tuple[Role, Modality],
    source_lang: Lang,
    target_lang: Lang,
    audio_view: AudioView,
) -> LoadedQwenSpeakerGrid:
    store_root = Path(root).expanduser()
    speaker_ids, row_specs = load_speaker_grid_manifest(store_root)
    dataset: MapStyleABC | None = None
    metadata_dataset: MapStyleABC | None = None
    cells: _SpeakerGridCells | None = None
    try:
        dataset = AnyDataset.from_store(store_root, split=split)
        metadata_dataset = AnyDataset.from_store(
            store_root,
            split=split,
            views=((text_ref[0], text_ref[1], TextView.TEXT),),
        )
        dataset.prepare()
        metadata_dataset.prepare()
        if audio_view is AudioView.WAVEFORM:
            dataset = AudioWaveformView(dataset, (audio_ref[0],))
        cells = _SpeakerGridCells(
            dataset,
            metadata_dataset=metadata_dataset,
            speaker_ids=speaker_ids,
            row_specs=row_specs,
            text_ref=text_ref,
            audio_ref=audio_ref,
            source_lang=source_lang,
            target_lang=target_lang,
            audio_view=audio_view,
        )
        return LoadedQwenSpeakerGrid(
            cells,
            speaker_ids=speaker_ids,
            row_specs=row_specs,
            text_ref=text_ref,
            audio_ref=audio_ref,
        )
    except BaseException:
        if cells is not None:
            _close(cells)
        else:
            _close(dataset)
            if metadata_dataset is not dataset:
                _close(metadata_dataset)
        raise


class LoadedQwenSpeakerGrid:
    """WMT19 source groups over one text-major flat Qwen speaker store."""

    def __init__(
        self,
        owner: MapStyleABC,
        *,
        speaker_ids: Sequence[str],
        row_specs: Sequence[SpeakerGridRow],
        text_ref: TextRef,
        audio_ref: tuple[Role, Modality],
        flat_indices: Sequence[int] | None = None,
    ) -> None:
        self._owner = owner
        self._speaker_ids = tuple(speaker_ids)
        self._row_specs = tuple(row_specs)
        self._text_ref = text_ref
        self._audio_ref = audio_ref
        self._closed = False
        self._source_indices, self._text_roles, self._rows_per_source = _grid_axes(self._row_specs)
        indices = tuple(range(len(owner))) if flat_indices is None else tuple(flat_indices)
        expected = len(self._row_specs) * len(self._speaker_ids)
        if len(indices) != expected:
            raise ValueError(
                f"speaker-grid rows describe {expected} cells but selection has "
                f"{len(indices)} cells."
            )
        self._cells = OrderedIndexView(owner, indices)

    @property
    def cells(self) -> OrderedIndexView:
        return self._cells

    @property
    def speaker_ids(self) -> tuple[str, ...]:
        return self._speaker_ids

    @property
    def row_specs(self) -> tuple[SpeakerGridRow, ...]:
        return self._row_specs

    @property
    def source_indices(self) -> tuple[int, ...]:
        return self._source_indices

    @property
    def text_roles(self) -> tuple[Role, ...]:
        return self._text_roles

    @property
    def text_ref(self) -> TextRef:
        return self._text_ref

    @property
    def audio_ref(self) -> tuple[Role, Modality]:
        return self._audio_ref

    @property
    def shape(self) -> tuple[int, int, int]:
        return len(self), self._rows_per_source, len(self.speaker_ids)

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        value = getattr(self._owner, "sealed", True)
        if type(value) is not bool:
            raise TypeError("speaker-grid cells sealed must be a boolean.")
        return value

    def __len__(self) -> int:
        self._ensure_open()
        return len(self.source_indices)

    def __getitem__(self, index: int) -> SpeechGridView:
        self._ensure_open()
        position = _position(index, len(self))
        row_start = position * self._rows_per_source
        cell_start = row_start * len(self.speaker_ids)
        cell_count = self._rows_per_source * len(self.speaker_ids)
        selected = OrderedIndexView(
            self._owner,
            self.cells.indices[cell_start : cell_start + cell_count],
        )
        texts = tuple(
            _text(selected[row * len(self.speaker_ids)], self.text_ref)
            for row in range(self._rows_per_source)
        )
        return SpeechGridView(
            selected,
            self.speaker_ids,
            texts,
            audio_ref=self.audio_ref,
        )

    def source(self, source_index: int) -> SpeechGridView:
        """Return one source sample as a shared speaker-first speech grid."""

        if type(source_index) is not int:
            raise TypeError("source_index must be an integer.")
        try:
            position = self.source_indices.index(source_index)
        except ValueError as exc:
            raise ValueError(
                f"source index {source_index} is not present in the speaker grid."
            ) from exc
        return self[position]

    def metadata_cell(self, index: int) -> Sample:
        """Read one local flat cell without loading its audio payload."""

        self._ensure_open()
        position = _position(index, len(self.cells))
        method = getattr(self._owner, "metadata_cell", None)
        if not callable(method):
            raise TypeError("Qwen speaker-grid owner does not expose metadata_cell().")
        return cast(Callable[[int], Sample], method)(self.cells.indices[position])

    def subset(self, source_indices: Sequence[int]) -> LoadedQwenSpeakerGrid:
        """Return complete source rectangles in the current manifest order."""

        self._ensure_open()
        if isinstance(source_indices, (str, bytes)) or not isinstance(
            source_indices, Sequence
        ):
            raise TypeError("source_indices must be a sequence of integers.")
        requested = tuple(source_indices)
        positions = {source_index: index for index, source_index in enumerate(self.source_indices)}
        selected_positions: list[int] = []
        previous = -1
        for offset, source_index in enumerate(requested):
            if type(source_index) is not int:
                raise TypeError(f"source_indices[{offset}] must be an integer.")
            try:
                position = positions[source_index]
            except KeyError as exc:
                raise ValueError(
                    f"source index {source_index} is not present in the speaker grid."
                ) from exc
            if position <= previous:
                raise ValueError(
                    "source_indices must be unique and follow the current manifest order."
                )
            selected_positions.append(position)
            previous = position

        row_indices = tuple(
            position * self._rows_per_source + row_offset
            for position in selected_positions
            for row_offset in range(self._rows_per_source)
        )
        speaker_count = len(self.speaker_ids)
        flat_indices = tuple(
            self.cells.indices[row_index * speaker_count + speaker_index]
            for row_index in row_indices
            for speaker_index in range(speaker_count)
        )
        return LoadedQwenSpeakerGrid(
            self._owner,
            speaker_ids=self.speaker_ids,
            row_specs=tuple(self.row_specs[index] for index in row_indices),
            text_ref=self.text_ref,
            audio_ref=self.audio_ref,
            flat_indices=flat_indices,
        )

    def select(
        self,
        *,
        source: int,
        text: int | Role | None = None,
        speaker: str | None = None,
    ) -> _SpeakerGridSelection:
        """Bind a waveform selection while preserving WMT19 role addressing."""

        return _SpeakerGridSelection(self, source, text, speaker)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._cells.close()

    def __enter__(self) -> LoadedQwenSpeakerGrid:
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Qwen speaker grid is closed.")


@dataclass(frozen=True)
class _SpeakerGridSelection:
    grid: LoadedQwenSpeakerGrid
    source_index: int
    text: int | Role | None
    speaker: str | None

    def load(self, *, view: AudioView | None = None) -> Any:
        if view not in {None, AudioView.WAVEFORM}:
            raise ValueError(
                "Qwen speaker-grid structured selections only expose waveform audio; "
                "tokenizer workflows must consume grid.cells."
            )
        selected = self.grid.source(self.source_index)
        text_index = _text_position(self.text, self.grid.text_roles)
        if text_index is None and self.speaker is None:
            return selected.full()
        if text_index is None:
            if self.speaker is None:
                raise AssertionError("speaker selection was unexpectedly empty.")
            return selected.by_speaker(self.speaker)
        if self.speaker is None:
            return selected.by_text(text_index)
        return selected.cell(text=text_index, speaker=self.speaker)


class _SpeakerGridCells(MapStyleABC):
    """Validate WMT19 manifest semantics while owning payload and metadata stores."""

    def __init__(
        self,
        dataset: Any,
        *,
        metadata_dataset: Any,
        speaker_ids: tuple[str, ...],
        row_specs: tuple[SpeakerGridRow, ...],
        text_ref: TextRef,
        audio_ref: tuple[Role, Modality],
        source_lang: Lang,
        target_lang: Lang,
        audio_view: AudioView,
    ) -> None:
        self.dataset = dataset
        self.metadata_dataset = metadata_dataset
        self.speaker_ids = speaker_ids
        self.row_specs = row_specs
        self.text_ref = text_ref
        self.audio_ref = audio_ref
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.audio_view = audio_view
        self._closed = False
        expected = len(row_specs) * len(speaker_ids)
        if len(dataset) != expected:
            raise ValueError(
                f"speaker-grid manifest describes {expected} cells but store has "
                f"{len(dataset)} samples."
            )
        if len(metadata_dataset) != expected:
            raise ValueError(
                f"speaker-grid manifest describes {expected} cells but metadata store has "
                f"{len(metadata_dataset)} samples."
            )

    def __len__(self) -> int:
        self._ensure_open()
        return len(self.dataset)

    def __getitem__(self, index: int) -> Sample:
        self._ensure_open()
        position = _position(index, len(self))
        return self._parse(position, self.dataset[position])

    def __getitems__(self, indices: Sequence[int]) -> list[Sample]:
        self._ensure_open()
        positions = tuple(_position(index, len(self)) for index in indices)
        getitems = getattr(self.dataset, "__getitems__", None)
        if callable(getitems):
            values = getitems(positions)
            if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
                raise TypeError("speaker-grid store batch must return a sequence.")
            samples = list(values)
            if len(samples) != len(positions):
                raise ValueError("speaker-grid store batch returned the wrong sample count.")
        else:
            samples = [self.dataset[index] for index in positions]
        return [
            self._parse(index, sample) for index, sample in zip(positions, samples, strict=True)
        ]

    def cost_row(self, index: int) -> Any:
        position = _position(index, len(self))
        method = getattr(self.dataset, "cost_row", None)
        return self.dataset[position] if not callable(method) else method(position)

    def metadata_cell(self, index: int) -> Sample:
        self._ensure_open()
        position = _position(index, len(self))
        row = self.metadata_dataset[position]
        if not isinstance(row, Mapping):
            raise TypeError("Qwen TTS speaker metadata cell must be a sample mapping.")
        sample = cast(Sample, row)
        row_spec = self.row_specs[position // len(self.speaker_ids)]
        text = _require_text_metadata(
            sample,
            text_ref=self.text_ref,
            row=row_spec,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
        )
        text.text()
        return sample

    def global_index(self, index: int) -> int:
        position = _position(index, len(self))
        method = getattr(self.dataset, "global_index", None)
        value = position if not callable(method) else method(position)
        if type(value) is not int:
            raise TypeError("speaker-grid store global_index() must return an integer.")
        return value

    def sample_id(self, index: int) -> str:
        position = _position(index, len(self))
        method = getattr(self.dataset, "sample_id", None)
        value = str(position) if not callable(method) else method(position)
        if not isinstance(value, str) or not value:
            raise ValueError("speaker-grid store sample_id() must return a non-empty string.")
        return value

    def universe_id(self) -> str | None:
        method = getattr(self.dataset, "universe_id", None)
        if not callable(method):
            return None
        value = method()
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(
                "speaker-grid store universe_id() must return a non-empty string or None."
            )
        return value

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        value = getattr(self.dataset, "sealed", True)
        if type(value) is not bool:
            raise TypeError("speaker-grid store sealed must be a boolean.")
        return value

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _close(self.dataset)
        if self.metadata_dataset is not self.dataset:
            _close(self.metadata_dataset)

    def _parse(self, index: int, row: object) -> Sample:
        if not isinstance(row, Mapping):
            raise TypeError("Qwen TTS speaker cell must be a sample mapping.")
        sample = cast(Sample, row)
        row_spec = self.row_specs[index // len(self.speaker_ids)]
        speaker_id = self.speaker_ids[index % len(self.speaker_ids)]
        if row_spec.sample_id is not None:
            expected_sample_id = f"{row_spec.sample_id}:{row_spec.role.value}:{speaker_id}"
            actual_sample_id = self.sample_id(index)
            if actual_sample_id != expected_sample_id:
                raise ValueError(
                    f"Qwen TTS speaker cell sample id {actual_sample_id!r} does not "
                    f"match manifest identity {expected_sample_id!r}."
                )
        _require_cell_metadata(
            sample,
            text_ref=self.text_ref,
            audio_ref=self.audio_ref,
            row=row_spec,
            speaker_id=speaker_id,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
        )
        audio = sample.get(self.audio_ref)
        if not isinstance(audio, AudioItem) or self.audio_view not in audio.views:
            raise ValueError(
                f"Qwen TTS speaker cell {index} does not provide the bound "
                f"{self.audio_view.value!r} audio view."
            )
        return sample

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Qwen speaker-grid cells are closed.")


def _grid_axes(
    rows: tuple[SpeakerGridRow, ...],
) -> tuple[tuple[int, ...], tuple[Role, ...], int]:
    if not rows:
        return (), (), 0
    groups: list[tuple[int, tuple[SpeakerGridRow, ...]]] = []
    start = 0
    while start < len(rows):
        source_index = rows[start].source_index
        stop = start + 1
        while stop < len(rows) and rows[stop].source_index == source_index:
            stop += 1
        groups.append((source_index, rows[start:stop]))
        start = stop
    source_indices = tuple(source_index for source_index, _ in groups)
    if len(set(source_indices)) != len(source_indices):
        raise ValueError("speaker-grid manifest source rows must be contiguous and unique.")
    text_roles = tuple(row.role for row in groups[0][1])
    if len(set(text_roles)) != len(text_roles):
        raise ValueError("speaker-grid manifest roles must be unique within each source.")
    for source_index, group in groups:
        roles = tuple(row.role for row in group)
        if roles != text_roles:
            raise ValueError(
                f"speaker-grid source {source_index} has text role order {roles!r}; "
                f"expected {text_roles!r}."
            )
        sample_ids = {row.sample_id for row in group}
        if len(sample_ids) != 1:
            raise ValueError(f"speaker-grid source {source_index} has inconsistent sample ids.")
    return source_indices, text_roles, len(text_roles)


def _require_cell_metadata(
    sample: Sample,
    *,
    text_ref: TextRef,
    audio_ref: tuple[Role, Modality],
    row: SpeakerGridRow,
    speaker_id: str,
    source_lang: Lang,
    target_lang: Lang,
) -> None:
    text = _require_text_metadata(
        sample,
        text_ref=text_ref,
        row=row,
        source_lang=source_lang,
        target_lang=target_lang,
    )
    actual_speaker = text.views.get(TextView.SPEAKERS)
    if not isinstance(actual_speaker, str):
        raise TypeError("Qwen TTS speaker cell TextView.SPEAKERS must be a string.")
    if actual_speaker != speaker_id:
        raise ValueError(
            f"Qwen TTS speaker cell speaker {actual_speaker!r} does not match "
            f"manifest speaker {speaker_id!r}."
        )
    audio = sample.get(audio_ref)
    if isinstance(audio, AudioItem):
        audio_speaker = audio.meta.get(AudioMeta.SPEAKER_ID)
        if audio_speaker is not None:
            if not isinstance(audio_speaker, str):
                raise TypeError("Qwen TTS AudioMeta.SPEAKER_ID must be a string.")
            if audio_speaker != speaker_id:
                raise ValueError(
                    f"Qwen TTS audio speaker {audio_speaker!r} does not match "
                    f"manifest speaker {speaker_id!r}."
                )


def _require_text_metadata(
    sample: Sample,
    *,
    text_ref: TextRef,
    row: SpeakerGridRow,
    source_lang: Lang,
    target_lang: Lang,
) -> TextItem:
    text = sample.get(text_ref)
    if not isinstance(text, TextItem):
        raise TypeError(f"Qwen TTS speaker cell must contain text at {text_ref!r}.")
    source_index = text.meta.get(TextMeta.SOURCE_INDEX)
    if type(source_index) is not int:
        raise TypeError("Qwen TTS speaker cell TextMeta.SOURCE_INDEX must be an integer.")
    if source_index != row.source_index:
        raise ValueError(
            f"Qwen TTS speaker cell source index {source_index} does not match "
            f"manifest source index {row.source_index}."
        )
    language = text.meta.get(TextMeta.LANG)
    if language is None:
        raise ValueError(f"Qwen TTS speaker cell text at {text_ref!r} is missing TextMeta.LANG.")
    if not isinstance(language, Lang):
        raise TypeError(
            f"Qwen TTS speaker cell text at {text_ref!r} has non-Lang language metadata."
        )
    expected_language = _row_language(
        row.role,
        source_lang=source_lang,
        target_lang=target_lang,
    )
    if expected_language is not None and language is not expected_language:
        raise ValueError(
            f"Qwen TTS speaker cell role {row.role.value!r} has language "
            f"{language.value!r}; expected {expected_language.value!r}."
        )
    if expected_language is None and language not in {source_lang, target_lang}:
        expected = ", ".join(sorted({source_lang.value, target_lang.value}))
        raise ValueError(
            f"Qwen TTS speaker cell language {language.value!r} is not one of: {expected}."
        )
    return text


def _row_language(
    role: Role,
    *,
    source_lang: Lang,
    target_lang: Lang,
) -> Lang | None:
    if role is Role.SOURCE:
        return source_lang
    if role is Role.TARGET:
        return target_lang
    return None


def _root_for_tokenizer(
    root: str | PathLike[str] | None,
    tokenizer: SpeakerGridTokenizer | str | None,
) -> Path:
    if tokenizer is None:
        return speaker_grid_root(root)
    resolved = SpeakerGridTokenizer(tokenizer)
    return speaker_grid_root(root, tokenizer=resolved.value)


def _text(sample: Sample, ref: TextRef) -> str:
    item = sample.get(ref)
    if not isinstance(item, TextItem):
        raise TypeError(f"Qwen TTS speaker cell must contain text at {ref!r}.")
    return item.text()


def _text_position(value: int | Role | None, roles: tuple[Role, ...]) -> int | None:
    if value is None:
        return None
    if isinstance(value, Role):
        try:
            return roles.index(value)
        except ValueError as exc:
            raise ValueError(
                f"text role {value.value!r} is not present in the speaker grid."
            ) from exc
    return _position(value, len(roles))


def _position(value: object, length: int) -> int:
    if type(value) is not int:
        raise TypeError("speaker-grid index must be an integer.")
    index = cast(int, value)
    if index < 0:
        index += length
    if index < 0 or index >= length:
        raise IndexError("speaker-grid index out of range.")
    return index


def _close(value: object) -> None:
    close = getattr(value, "close", None)
    if callable(close):
        close()
        return
    dataset = getattr(value, "dataset", None)
    if dataset is not None and dataset is not value:
        nested_close = getattr(dataset, "close", None)
        if callable(nested_close):
            nested_close()


__all__ = [
    "LoadedQwenSpeakerGrid",
    "QwenSpeakerGrid",
    "SpeakerGridTokenizer",
    "qwen_speaker_grid",
]
