from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from anydataset.dataset import (
    AudioWaveformView,
    MapStyleABC,
    OrderedIndexView,
    SpeechGridView,
)
from anydataset.types import (
    AudioItem,
    AudioView,
    FileBytes,
    Lang,
    Modality,
    Role,
    TextItem,
    TextMeta,
    TextView,
)

from zhuyin.datasets import wmt19 as loader
from zhuyin.datasets.wmt19 import _qwen_speaker_grid as implementation
from zhuyin.datasets.wmt19._qwen_tts_resource import speaker_grid_manifest_path


def test_wmt19_tts_family_modules_expose_semantic_entrances() -> None:
    assert (
        loader.SpeakerGridTokenizer("longcat")
        is loader.SpeakerGridTokenizer.LONGCAT
    )
    assert loader.SpeakerGridTokenizer("dac") is loader.SpeakerGridTokenizer.DAC
    assert tuple(tokenizer.value for tokenizer in loader.SpeakerGridTokenizer) == (
        "bicodec",
        "dac",
        "glm4",
        "longcat",
    )
    assert loader.qwen_speaker_grid.__name__ == "qwen_speaker_grid"
    assert isinstance(loader.qwen_speaker_grid(), loader.QwenSpeakerGrid)
    assert not hasattr(loader, "speaker_grid_grid")
    assert not hasattr(loader, "SpeakerGridGrid")
    assert not hasattr(loader, "SpeakerGridGridView")
    assert loader.qwen_speaker_grid().filter(None).filter_revision is None


def test_qwen_tts_speaker_grid_loader_returns_source_text_speaker_grid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flat = [{}, {}, {}, {}, {}, {}, {}, {}]
    calls: list[Any] = []
    _write_speaker_grid_manifest(
        tmp_path,
        (
            (0, Role.SOURCE, "Vivian"),
            (0, Role.SOURCE, "Ryan"),
            (0, Role.TARGET, "Vivian"),
            (0, Role.TARGET, "Ryan"),
            (1, Role.SOURCE, "Vivian"),
            (1, Role.SOURCE, "Ryan"),
            (1, Role.TARGET, "Vivian"),
            (1, Role.TARGET, "Ryan"),
        ),
    )

    def fake_from_store(
        path: str | Path,
        split: str | None = None,
        *,
        views: tuple[tuple[Role, Modality, object], ...] | None = None,
    ) -> _ParsedCells:
        calls.append((Path(path), split, views))
        return _parsed_cells(flat)

    monkeypatch.setattr(implementation.AnyDataset, "from_store", fake_from_store)

    grid = loader.qwen_speaker_grid(
        root=tmp_path,
        split="dev",
    ).load()

    assert grid.shape == (2, 2, 2)
    assert isinstance(grid.cells, OrderedIndexView)
    assert grid.shape == (2, 2, 2)
    assert len(grid) == 2
    assert grid.speaker_ids == ("Vivian", "Ryan")
    assert grid.source_indices == (0, 1)
    assert grid.text_roles == (Role.SOURCE, Role.TARGET)
    assert not hasattr(grid, "roles")
    assert tuple(row.source_index for row in grid.row_specs) == (0, 0, 1, 1)
    assert tuple(row.role for row in grid.row_specs) == (
        Role.SOURCE,
        Role.TARGET,
        Role.SOURCE,
        Role.TARGET,
    )
    assert len(grid.cells) == len(flat)
    assert calls == [
        (tmp_path, "dev", None),
        (
            tmp_path,
            "dev",
            ((Role.DEFAULT, Modality.TEXT, TextView.TEXT),),
        ),
    ]


def test_qwen_tts_speaker_grid_exposes_row_metadata_and_speaker_axis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = (
        (0, Role.SOURCE, "Vivian"),
        (0, Role.SOURCE, "Ryan"),
        (0, Role.TARGET, "Vivian"),
        (0, Role.TARGET, "Ryan"),
        (1, Role.SOURCE, "Vivian"),
        (1, Role.SOURCE, "Ryan"),
        (1, Role.TARGET, "Vivian"),
        (1, Role.TARGET, "Ryan"),
    )
    cells = [
        _flat_speaker_grid_sample(
            text,
            source_index=source_index,
            speaker_id=speaker_id,
            role=role,
        )
        for text, (source_index, role, speaker_id) in zip(
            ("你好", "你好", "hello", "hello", "世界", "世界", "world", "world"),
            entries,
            strict=True,
        )
    ]
    _write_speaker_grid_manifest(tmp_path, entries)
    monkeypatch.setattr(implementation.AnyDataset, "from_store", _from_store(cells))

    grid = loader.qwen_speaker_grid(root=tmp_path).load()
    source_block = grid[1]
    block = grid.select(source=1, text=Role.TARGET, speaker="Ryan").load()
    slot_block = grid.select(source=1, text=1, speaker="Ryan").load()

    assert grid.shape == (2, 2, 2)
    assert grid.source_indices == (0, 1)
    assert grid.text_roles == (Role.SOURCE, Role.TARGET)
    assert grid.speaker_ids == ("Vivian", "Ryan")
    assert len(grid.cells) == 8
    assert isinstance(source_block, SpeechGridView)
    assert source_block.shape == (2, 2)
    assert source_block.texts == ("世界", "world")
    assert block.waveforms.shape[:3] == (1, 1, 1)
    assert block.texts == (("world",),)
    assert block.speaker_ids == (("Ryan",),)
    assert slot_block.texts == block.texts
    assert slot_block.speaker_ids == block.speaker_ids


def test_qwen_tts_speaker_grid_rejects_inconsistent_role_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_speaker_grid_manifest(
        tmp_path,
        (
            (0, Role.SOURCE, "Vivian"),
            (0, Role.SOURCE, "Ryan"),
            (0, Role.TARGET, "Vivian"),
            (0, Role.TARGET, "Ryan"),
            (1, Role.TARGET, "Vivian"),
            (1, Role.TARGET, "Ryan"),
            (1, Role.SOURCE, "Vivian"),
            (1, Role.SOURCE, "Ryan"),
        ),
    )
    monkeypatch.setattr(
        implementation.AnyDataset,
        "from_store",
        _from_store([{}, {}, {}, {}, {}, {}, {}, {}]),
    )

    with pytest.raises(ValueError, match="text role order"):
        loader.qwen_speaker_grid(root=tmp_path).load()


def test_qwen_tts_speaker_grid_loader_rejects_reordered_speakers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_speaker_grid_manifest(
        tmp_path,
        (
            (0, Role.SOURCE, "Vivian"),
            (0, Role.SOURCE, "Ryan"),
            (0, Role.TARGET, "Ryan"),
            (0, Role.TARGET, "Vivian"),
        ),
    )
    monkeypatch.setattr(
        implementation.AnyDataset,
        "from_store",
        _from_store([{}, {}, {}, {}]),
    )

    with pytest.raises(ValueError, match=r"expected \('Vivian', 'Ryan'\)"):
        loader.qwen_speaker_grid(root=tmp_path).load()


def test_qwen_tts_speaker_grid_preserves_wmt_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = (
        (0, Role.SOURCE, "Vivian"),
        (0, Role.SOURCE, "Ryan"),
        (0, Role.TARGET, "Vivian"),
        (0, Role.TARGET, "Ryan"),
        (1, Role.SOURCE, "Vivian"),
        (1, Role.SOURCE, "Ryan"),
        (1, Role.TARGET, "Vivian"),
        (1, Role.TARGET, "Ryan"),
    )
    texts = ("你好", "你好", "hello", "hello", "世界", "世界", "world", "world")
    cells = [
        _flat_speaker_grid_sample(
            text,
            source_index=source_index,
            speaker_id=speaker_id,
            role=role,
        )
        for text, (source_index, role, speaker_id) in zip(texts, entries, strict=True)
    ]
    _write_speaker_grid_manifest(tmp_path, entries)
    monkeypatch.setattr(implementation.AnyDataset, "from_store", _from_store(cells))

    grid = loader.qwen_speaker_grid(root=tmp_path).load()
    source_block = grid.select(source=0, text=Role.SOURCE, speaker="Vivian").load()
    target_block = grid.select(source=1, text=Role.TARGET, speaker="Vivian").load()

    assert source_block.texts == (("你好",),)
    assert source_block.speaker_ids == (("Vivian",),)
    assert target_block.texts == (("world",),)
    assert target_block.speaker_ids == (("Vivian",),)
    source_text = cast(TextItem, grid.cells[0][(Role.DEFAULT, Modality.TEXT)])
    target_text = cast(TextItem, grid.cells[2][(Role.DEFAULT, Modality.TEXT)])
    assert source_text.meta[TextMeta.LANG] is Lang.ZH
    assert target_text.meta[TextMeta.LANG] is Lang.EN


def test_qwen_tts_speaker_grid_metadata_cell_uses_text_store_and_subset_indices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = (
        (10, Role.SOURCE, "Vivian"),
        (20, Role.SOURCE, "Vivian"),
    )
    payload_reads: list[int] = []
    metadata_reads: list[int] = []
    payload_owner = _ParsedCells([{}, {}], accesses=payload_reads)
    metadata_owner = _ParsedCells(
        [
            _text_metadata_sample("first", source_index=10, role=Role.SOURCE),
            _text_metadata_sample("second", source_index=20, role=Role.SOURCE),
        ],
        accesses=metadata_reads,
    )
    _write_speaker_grid_manifest(tmp_path, entries)

    def fake_from_store(
        _root: str | Path,
        split: str | None = None,
        *,
        views: tuple[tuple[Role, Modality, object], ...] | None = None,
    ) -> _ParsedCells:
        assert split == "train"
        if views is None:
            return payload_owner
        assert views == ((Role.DEFAULT, Modality.TEXT, TextView.TEXT),)
        return metadata_owner

    monkeypatch.setattr(implementation.AnyDataset, "from_store", fake_from_store)

    grid = loader.qwen_speaker_grid(root=tmp_path).load().subset((20,))
    cell = grid.metadata_cell(0)
    text = cast(TextItem, cell[Role.DEFAULT, Modality.TEXT])

    assert text.text() == "second"
    assert TextView.SPEAKERS not in text.views
    assert (Role.DEFAULT, Modality.AUDIO) not in cell
    assert payload_reads == []
    assert metadata_reads == [1]
    grid.close()


def test_qwen_tts_speaker_grid_decodes_file_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_speaker_grid_manifest(tmp_path, ((0, Role.SOURCE, "Vivian"),))
    cells = [
        _flat_speaker_grid_sample(
            "hello",
            source_index=0,
            speaker_id="Vivian",
            audio_view=AudioView.FILE,
            audio_value=FileBytes(b"encoded-opus", ".opus"),
        )
    ]

    def fake_load(source: Any):
        assert source.data == b"encoded-opus"
        assert source.suffix == ".opus"
        return torch.arange(8, dtype=torch.float32).reshape(2, 4), 24_000

    monkeypatch.setattr(implementation.AnyDataset, "from_store", _from_store(cells))
    monkeypatch.setattr(
        implementation,
        "AudioWaveformView",
        lambda dataset, roles: AudioWaveformView(
            dataset,
            roles,
            audio_loader=fake_load,
        ),
    )

    sample = loader.qwen_speaker_grid(root=tmp_path).load().cells[0]
    audio = cast(AudioItem, sample[Role.DEFAULT, Modality.AUDIO])
    waveform, sample_rate = audio.views[AudioView.WAVEFORM]

    assert set(audio.views) == {AudioView.WAVEFORM}
    assert waveform.shape == (2, 4)
    assert sample_rate == 24_000


def test_qwen_tts_speaker_grid_decodes_store_file_bytes_with_suffix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"encoded-opus-from-path"
    _write_speaker_grid_manifest(tmp_path, ((0, Role.SOURCE, "Vivian"),))
    cells = [
        _flat_speaker_grid_sample(
            "hello",
            source_index=0,
            speaker_id="Vivian",
            audio_view=AudioView.FILE,
            audio_value=FileBytes(payload, ".ogg"),
        )
    ]

    def fake_load(source: Any):
        assert source == FileBytes(payload, ".ogg")
        return torch.arange(4, dtype=torch.float32).reshape(1, 4), 24_000

    monkeypatch.setattr(implementation.AnyDataset, "from_store", _from_store(cells))
    monkeypatch.setattr(
        implementation,
        "AudioWaveformView",
        lambda dataset, roles: AudioWaveformView(
            dataset,
            roles,
            audio_loader=fake_load,
        ),
    )

    sample = loader.qwen_speaker_grid(root=tmp_path).load().cells[0]
    audio = cast(AudioItem, sample[Role.DEFAULT, Modality.AUDIO])
    waveform, sample_rate = audio.views[AudioView.WAVEFORM]

    assert set(audio.views) == {AudioView.WAVEFORM}
    assert torch.equal(waveform, torch.arange(4, dtype=torch.float32).reshape(1, 4))
    assert sample_rate == 24_000


def test_qwen_tts_speaker_grid_loader_requires_cell_language(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = (
        (0, Role.SOURCE, "Vivian"),
        (0, Role.SOURCE, "Ryan"),
    )
    cells = [
        _flat_speaker_grid_sample(
            "hello",
            source_index=0,
            speaker_id=speaker_id,
            include_language=False,
        )
        for _, _, speaker_id in entries
    ]
    _write_speaker_grid_manifest(tmp_path, entries)
    monkeypatch.setattr(implementation.AnyDataset, "from_store", _from_store(cells))

    grid = loader.qwen_speaker_grid(root=tmp_path).load()

    with pytest.raises(ValueError, match="missing TextMeta.LANG"):
        grid.select(source=0, text=Role.SOURCE, speaker="Vivian").load()


def test_qwen_tts_speaker_grid_tokenizer_view_uses_the_same_selection_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = (
        (0, Role.SOURCE, "Vivian"),
        (0, Role.SOURCE, "Ryan"),
        (0, Role.TARGET, "Vivian"),
        (0, Role.TARGET, "Ryan"),
    )
    cells = [
        _flat_speaker_grid_sample(
            text,
            source_index=source_index,
            speaker_id=speaker_id,
            role=role,
            audio_view=AudioView.LONGCAT,
            audio_value=torch.tensor([[index + 1]]),
        )
        for index, (text, (source_index, role, speaker_id)) in enumerate(
            zip(("source", "source", "target", "target"), entries, strict=True)
        )
    ]
    _write_speaker_grid_manifest(tmp_path, entries)
    monkeypatch.setattr(implementation.AnyDataset, "from_store", _from_store(cells))

    grid = loader.qwen_speaker_grid(
        tokenizer=loader.SpeakerGridTokenizer.LONGCAT,
        root=tmp_path,
    ).load()
    assert grid.shape == (1, 2, 2)
    assert grid.source_indices == (0,)
    assert grid.text_roles == (Role.SOURCE, Role.TARGET)
    assert torch.equal(
        cast(AudioItem, grid.cells[2][Role.DEFAULT, Modality.AUDIO]).views[AudioView.LONGCAT],
        torch.tensor([[3]]),
    )
    with pytest.raises(ValueError, match="only expose waveform"):
        grid.select(source=0, text=Role.TARGET, speaker="Vivian").load(view=AudioView.LONGCAT)


def test_qwen_tts_speaker_grid_tokenizer_view_uses_unified_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = (
        (0, Role.SOURCE, "Vivian"),
        (0, Role.TARGET, "Vivian"),
    )
    cells = [
        _flat_speaker_grid_sample(
            text,
            source_index=source_index,
            speaker_id=speaker_id,
            role=role,
            audio_view=AudioView.LONGCAT,
            audio_value=torch.tensor([[index + 1]]),
        )
        for index, (text, (source_index, role, speaker_id)) in enumerate(
            zip(("source", "target"), entries, strict=True)
        )
    ]
    _write_speaker_grid_manifest(tmp_path, entries)
    monkeypatch.setattr(implementation.AnyDataset, "from_store", _from_store(cells))

    grid = loader.qwen_speaker_grid(
        tokenizer=loader.SpeakerGridTokenizer.LONGCAT,
        root=tmp_path,
    ).load()

    assert grid.shape == (1, 2, 1)
    assert grid.source_indices == (0,)
    assert grid.text_roles == (Role.SOURCE, Role.TARGET)


def test_qwen_tts_speaker_grid_loader_requires_manifest(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="speaker-grid manifest does not exist"):
        loader.qwen_speaker_grid(root=tmp_path).load()


def test_qwen_tts_speaker_grid_loader_validates_manifest_store_length(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_speaker_grid_manifest(
        tmp_path,
        (
            (0, Role.SOURCE, "Vivian"),
            (0, Role.SOURCE, "Ryan"),
            (0, Role.TARGET, "Vivian"),
            (0, Role.TARGET, "Ryan"),
        ),
    )
    monkeypatch.setattr(
        implementation.AnyDataset,
        "from_store",
        _from_store([{}, {}]),
    )

    with pytest.raises(ValueError, match="describes 4 cells but store has 2"):
        loader.qwen_speaker_grid(root=tmp_path).load()


def test_qwen_tts_speaker_grid_validates_language_by_manifest_role(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_speaker_grid_manifest(tmp_path, ((0, Role.SOURCE, "Vivian"),))
    cells = [
        _flat_speaker_grid_sample(
            "hello",
            source_index=0,
            speaker_id="Vivian",
            role=Role.SOURCE,
            language=Lang.EN,
        )
    ]
    monkeypatch.setattr(implementation.AnyDataset, "from_store", _from_store(cells))

    grid = loader.qwen_speaker_grid(root=tmp_path).load()
    with pytest.raises(ValueError, match="role 'source'.*expected 'zh'"):
        grid[0].full()
    grid.close()


def test_qwen_tts_speaker_grid_rejects_manifest_sample_id_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_speaker_grid_manifest(
        tmp_path,
        (
            (0, Role.SOURCE, "Vivian"),
            (0, Role.SOURCE, "Ryan"),
        ),
        sample_ids={0: "source-a"},
    )
    cells = [
        _flat_speaker_grid_sample(
            "hello",
            source_index=0,
            speaker_id=speaker_id,
        )
        for speaker_id in ("Vivian", "Ryan")
    ]
    owner = _ParsedCells(
        cells,
        sample_ids=("source-a:source:Vivian", "wrong-cell-id"),
    )
    metadata_owner = _ParsedCells(cells)
    monkeypatch.setattr(
        implementation.AnyDataset,
        "from_store",
        lambda _root, split=None, *, views=None: (
            owner if views is None else metadata_owner
        ),
    )

    grid = loader.qwen_speaker_grid(root=tmp_path).load()
    with pytest.raises(ValueError, match="does not match manifest identity"):
        grid.cells[1]
    grid.close()


def test_qwen_tts_speaker_grid_context_closes_store_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_speaker_grid_manifest(tmp_path, ((0, Role.SOURCE, "Vivian"),))
    owner = _ParsedCells(
        [
            _flat_speaker_grid_sample(
                "hello",
                source_index=0,
                speaker_id="Vivian",
            )
        ]
    )
    metadata_owner = _ParsedCells(owner.cells)
    monkeypatch.setattr(
        implementation.AnyDataset,
        "from_store",
        lambda _root, split=None, *, views=None: (
            owner if views is None else metadata_owner
        ),
    )

    with loader.qwen_speaker_grid(root=tmp_path).load() as grid:
        assert isinstance(grid.cells, OrderedIndexView)
        assert grid[0].full().texts == (("hello",),)

    grid.close()
    assert owner.close_calls == 1
    assert metadata_owner.close_calls == 1
    with pytest.raises(RuntimeError, match="closed"):
        grid.cells[0]


def test_qwen_tts_speaker_grid_closes_store_when_construction_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_speaker_grid_manifest(
        tmp_path,
        (
            (0, Role.SOURCE, "Vivian"),
            (0, Role.SOURCE, "Ryan"),
        ),
    )
    owner = _ParsedCells(
        [
            _flat_speaker_grid_sample(
                "hello",
                source_index=0,
                speaker_id="Vivian",
            )
        ]
    )
    metadata_owner = _ParsedCells(owner.cells)
    monkeypatch.setattr(
        implementation.AnyDataset,
        "from_store",
        lambda _root, split=None, *, views=None: (
            owner if views is None else metadata_owner
        ),
    )

    with pytest.raises(ValueError, match="describes 2 cells but store has 1"):
        loader.qwen_speaker_grid(root=tmp_path).load()

    assert owner.close_calls == 1
    assert metadata_owner.close_calls == 1


def _flat_speaker_grid_sample(
    text: str,
    *,
    source_index: int,
    speaker_id: str,
    role: Role = Role.SOURCE,
    audio_view: AudioView = AudioView.WAVEFORM,
    audio_value: object | None = None,
    language: object | None = None,
    include_language: bool = True,
) -> dict[tuple[Role, Modality], TextItem | AudioItem]:
    value = (torch.ones(1, 2), 24_000) if audio_value is None else audio_value
    text_meta: dict[TextMeta, object] = {TextMeta.SOURCE_INDEX: source_index}
    if include_language:
        text_meta[TextMeta.LANG] = _role_lang(role) if language is None else language
    return {
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: text, TextView.SPEAKERS: speaker_id},
            meta=text_meta,
        ),
        (Role.DEFAULT, Modality.AUDIO): AudioItem(views={audio_view: value}),
    }


def _text_metadata_sample(
    text: str,
    *,
    source_index: int,
    role: Role,
) -> dict[tuple[Role, Modality], TextItem]:
    return {
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: text},
            meta={
                TextMeta.SOURCE_INDEX: source_index,
                TextMeta.LANG: _role_lang(role),
            },
        )
    }


class _ParsedCells(MapStyleABC):
    def __init__(
        self,
        cells: list[Any],
        *,
        sample_ids: tuple[str, ...] | None = None,
        accesses: list[int] | None = None,
    ) -> None:
        self.cells = cells
        self.sample_ids = sample_ids
        self.accesses = accesses
        self.closed = False
        self.close_calls = 0

    def prepare(self) -> _ParsedCells:
        return self

    def __len__(self) -> int:
        return len(self.cells)

    def __getitem__(self, index: int) -> Any:
        if self.accesses is not None:
            self.accesses.append(index)
        return self.cells[index]

    def sample_id(self, index: int) -> str:
        if self.sample_ids is None:
            return str(index)
        return self.sample_ids[index]

    def close(self) -> None:
        self.closed = True
        self.close_calls += 1


def _from_store(cells: list[Any]):
    def dataset(
        _root: str | Path,
        split: str | None = None,
        *,
        views: tuple[tuple[Role, Modality, object], ...] | None = None,
    ) -> _ParsedCells:
        return _ParsedCells(cells)

    return dataset


def _parsed_cells(cells: list[Any]) -> _ParsedCells:
    return _ParsedCells(cells)


def _role_lang(role: Role) -> Lang:
    if role is Role.SOURCE:
        return Lang.ZH
    if role is Role.TARGET:
        return Lang.EN
    raise ValueError(f"unsupported role: {role!r}")


def _write_speaker_grid_manifest(
    root: Path,
    entries: tuple[tuple[int, Role, str], ...],
    *,
    sample_ids: dict[int, str] | None = None,
) -> None:
    path = speaker_grid_manifest_path(root)
    lines = [
        json.dumps(
            {
                "flat_index": flat_index,
                "source_index": source_index,
                "role": role.value,
                "speaker_id": speaker_id,
                **({} if sample_ids is None else {"sample_id": sample_ids[source_index]}),
            }
        )
        for flat_index, (source_index, role, speaker_id) in enumerate(entries)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
