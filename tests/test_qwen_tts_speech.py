from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from anydataset.dataset.speaker import (
    SpeakerAssignment,
    SpeakerAudioGrid,
    SpeakerCartesianDataset,
    SpeakerIdDataset,
)
from anydataset.types import (
    AudioItem,
    AudioView,
    Lang,
    Modality,
    Role,
    TextItem,
    TextMeta,
    TextView,
)

from scripts import _qwen_tts_speech as workflow
from zhuyin.datasets._qwen_tts_grid import speaker_grid_manifest_path
from zhuyin.datasets.wmt19 import moss_tts
from zhuyin.datasets.wmt19 import qwen_tts as loader


def test_wmt19_tts_family_modules_expose_semantic_entrances() -> None:
    assert loader.Codec("longcat") is loader.Codec.LONGCAT
    assert loader.speaker_grid.__name__ == "speaker_grid"
    assert isinstance(loader.speaker_grid(), loader.SpeakerGridView)
    assert not hasattr(loader, "speaker_grid_grid")
    assert not hasattr(loader, "SpeakerGridGrid")
    assert not hasattr(loader, "SpeakerGridGridView")
    assert loader.speaker_grid().filter(None) == loader.speaker_grid()
    with pytest.raises(NotImplementedError, match="source_filter"):
        loader.speaker_grid().filter("speech_translation_v1")
    assert isinstance(moss_tts.waveform(), moss_tts.View)
    assert moss_tts.text().filter(None).filter_value is None
    assert moss_tts.codec("longcat").codec_value is moss_tts.Codec.LONGCAT
    assert not hasattr(moss_tts, "dataset")


def test_speaker_dataset_factory_assigns_multiple_text_references() -> None:
    source_ref = (Role.SOURCE, Modality.TEXT)
    target_ref = (Role.TARGET, Modality.TEXT)

    def dataset_factory():
        return [
            {
                source_ref: TextItem(views={TextView.TEXT: "你好"}),
                target_ref: TextItem(views={TextView.TEXT: "hello"}),
                (Role.DEFAULT, Modality.AUDIO): AudioItem(
                    views={AudioView.WAVEFORM: "unselected"}
                ),
            }
        ]

    factory = workflow.SpeakerDatasetFactory(
        dataset_factory,
        {
            source_ref: SpeakerAssignment(("Vivian",)),
            target_ref: SpeakerAssignment(("Ryan",)),
        },
    )

    dataset = factory()
    sample = dataset[0]

    assert isinstance(dataset.dataset, SpeakerIdDataset)
    assert set(sample) == {source_ref, target_ref}
    source = cast(TextItem, sample[source_ref])
    target = cast(TextItem, sample[target_ref])
    assert source.views[TextView.SPEAKERS] == "Vivian"
    assert target.views[TextView.SPEAKERS] == "Ryan"


def test_speaker_dataset_factory_rejects_empty_assignments() -> None:
    factory = workflow.SpeakerDatasetFactory(lambda: [], {})

    with pytest.raises(ValueError, match="assignments must be a non-empty mapping"):
        factory()


def test_speaker_grid_factory_expands_selected_text_reference() -> None:
    text_ref = (Role.DEFAULT, Modality.TEXT)

    def dataset_factory():
        return [
            {
                text_ref: TextItem(views={TextView.TEXT: "hello"}),
                (Role.DEFAULT, Modality.AUDIO): AudioItem(
                    views={AudioView.WAVEFORM: "unselected"}
                ),
            }
        ]

    dataset = workflow.SpeakerGridDatasetFactory(
        dataset_factory,
        ("Vivian", "Ryan"),
        text_ref,
    )()

    assert isinstance(dataset.dataset, SpeakerCartesianDataset)
    assert len(dataset) == 2
    assert set(dataset[0]) == {text_ref}
    first = cast(TextItem, dataset[0][text_ref])
    second = cast(TextItem, dataset[1][text_ref])
    assert first.views[TextView.SPEAKERS] == "Vivian"
    assert second.views[TextView.SPEAKERS] == "Ryan"
    assert first.meta[TextMeta.SOURCE_INDEX] == 0
    assert second.meta[TextMeta.SOURCE_INDEX] == 0


def test_materialize_qwen_tts_speech_builds_multi_ref_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_ref = (Role.SOURCE, Modality.TEXT)
    target_ref = (Role.TARGET, Modality.TEXT)
    calls: dict[str, Any] = {}

    class FakeMaterializer:
        def __init__(self, output_dir: Path, **kwargs: Any) -> None:
            calls["output_dir"] = output_dir
            calls["init"] = kwargs

        def write(self, **kwargs: Any) -> Path:
            calls["write"] = kwargs
            return tmp_path / "ready"

    monkeypatch.setattr(workflow, "ModalityMaterializer", FakeMaterializer)
    assignments = {
        source_ref: SpeakerAssignment(("Vivian",), mode="cycle"),
        target_ref: SpeakerAssignment(("Ryan",), mode="cycle"),
    }

    result = workflow.materialize_qwen_tts_speech(
        text_dataset_factory=lambda: [
            {
                source_ref: TextItem(views={TextView.TEXT: "你好"}),
                target_ref: TextItem(views={TextView.TEXT: "hello"}),
            }
        ],
        assignments=assignments,
        output_dir=tmp_path / "store",
        devices="cpu",
    )

    assert result == tmp_path / "ready"
    assert set(calls["init"]["keep_schema"]) == {source_ref, target_ref}
    dataset = calls["write"]["dataset_factory"]()
    assert dataset[0][source_ref].views[TextView.SPEAKERS] == "Vivian"
    assert dataset[0][target_ref].views[TextView.SPEAKERS] == "Ryan"
    assert isinstance(calls["write"]["provider_factory"], workflow.QwenProviderFactory)
    assert calls["write"]["devices"] == "cpu"
    assert calls["init"]["num_workers"] == 4
    assert calls["init"]["prefetch_factor"] == 2
    assert calls["init"]["write_workers"] == 4
    assert calls["init"]["write_prefetch"] == 8
    assert calls["init"]["commit_samples"] == 64


def test_materialize_qwen_tts_speaker_grid_keeps_source_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, Any] = {}

    class FakeMaterializer:
        def __init__(self, _output_dir: Path, **kwargs: Any) -> None:
            calls["init"] = kwargs

        def write(self, **kwargs: Any) -> Path:
            calls["write"] = kwargs
            return tmp_path / "ready"

    monkeypatch.setattr(workflow, "ModalityMaterializer", FakeMaterializer)
    text_ref = (Role.DEFAULT, Modality.TEXT)

    workflow.materialize_qwen_tts_speaker_grid(
        text_dataset_factory=lambda: [
            {text_ref: TextItem(views={TextView.TEXT: "hello"})}
        ],
        speaker_ids=("Vivian", "Ryan"),
        output_dir=tmp_path / "store",
    )

    requirement = calls["init"]["keep_schema"][text_ref]
    assert requirement.meta == frozenset({TextMeta.SOURCE_INDEX, TextMeta.LANG})
    dataset = calls["write"]["dataset_factory"]()
    assert dataset[0][text_ref].meta[TextMeta.SOURCE_INDEX] == 0
    assert dataset[1][text_ref].meta[TextMeta.SOURCE_INDEX] == 0


def test_qwen_opus_encoder_writes_file_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, Any] = {}

    class FakeTorchAudio:
        @staticmethod
        def save(target, waveform, sample_rate: int, **kwargs: Any) -> None:
            calls["shape"] = tuple(waveform.shape)
            calls["dtype"] = waveform.dtype
            calls["sample_rate"] = sample_rate
            calls["options"] = kwargs
            Path(target).write_bytes(b"encoded-opus")

    monkeypatch.setattr(workflow, "_torchaudio", lambda: FakeTorchAudio)
    item = AudioItem(
        views={AudioView.WAVEFORM: (torch.ones(1, 8), 24_000)},
    )

    encoded = workflow._encode_opus(item, 0.5)

    assert encoded.views == {AudioView.FILE: b"encoded-opus"}
    assert calls == {
        "shape": (1, 8),
        "dtype": torch.float32,
        "sample_rate": 24_000,
        "options": {
            "channels_first": True,
            "format": "ogg",
            "encoding": "OPUS",
            "compression": 0.5,
        },
    }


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

    def fake_dataset(spec: Any, parse_fn: Any = None):
        calls.append(spec)
        return _parsed_cells(flat, parse_fn)

    monkeypatch.setattr(loader, "AnyDataset", fake_dataset)

    grid = loader.speaker_grid(
        root=tmp_path,
        split="dev",
    ).load()

    assert isinstance(grid, SpeakerAudioGrid)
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
    assert calls[0].path == str(tmp_path)
    assert calls[0].split == "dev"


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
        )
    ]
    _write_speaker_grid_manifest(tmp_path, entries)
    monkeypatch.setattr(loader, "AnyDataset", _any_dataset(cells))

    grid = loader.speaker_grid(root=tmp_path).load()
    source_block = grid[1]
    block = grid.select(source=1, text=Role.TARGET, speaker="Ryan").load()
    slot_block = grid.select(source=1, text=1, speaker="Ryan").load()

    assert grid.shape == (2, 2, 2)
    assert grid.source_indices == (0, 1)
    assert grid.text_roles == (Role.SOURCE, Role.TARGET)
    assert grid.speaker_ids == ("Vivian", "Ryan")
    assert len(grid.cells) == 8
    assert source_block.shape == (2, 2)
    assert source_block.text_indices == (2, 3)
    assert source_block.source_indices == (1, 1)
    assert source_block.roles == (Role.SOURCE, Role.TARGET)
    assert source_block.texts == ("世界", "world")
    assert block.shape == (1, 1)
    assert block.text_indices == (3,)
    assert block.source_indices == (1,)
    assert block.roles == (Role.TARGET,)
    assert block.texts == ("world",)
    assert block.speaker_ids == ("Ryan",)
    assert slot_block.text_indices == block.text_indices
    assert slot_block.roles == block.roles
    assert slot_block.texts == block.texts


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
        loader,
        "AnyDataset",
        _any_dataset([{}, {}, {}, {}, {}, {}, {}, {}]),
    )

    with pytest.raises(ValueError, match="text role order"):
        loader.speaker_grid(root=tmp_path).load()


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
    monkeypatch.setattr(loader, "AnyDataset", _any_dataset([{}, {}, {}, {}]))

    with pytest.raises(ValueError, match=r"expected \('Vivian', 'Ryan'\)"):
        loader.speaker_grid(root=tmp_path).load()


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
        for text, (source_index, role, speaker_id) in zip(texts, entries)
    ]
    _write_speaker_grid_manifest(tmp_path, entries)
    monkeypatch.setattr(loader, "AnyDataset", _any_dataset(cells))

    grid = loader.speaker_grid(root=tmp_path).load()
    source_block = grid.select(source=0, text=Role.SOURCE, speaker="Vivian").load()
    target_block = grid.select(source=1, text=Role.TARGET, speaker="Vivian").load()

    assert source_block.text_indices == (0,)
    assert source_block.source_indices == (0,)
    assert source_block.roles == (Role.SOURCE,)
    assert source_block.texts == ("你好",)
    assert source_block.speaker_ids == ("Vivian",)
    assert target_block.text_indices == (3,)
    assert target_block.source_indices == (1,)
    assert target_block.roles == (Role.TARGET,)
    assert target_block.texts == ("world",)
    assert target_block.speaker_ids == ("Vivian",)
    source_text = cast(TextItem, grid.cells[0][(Role.DEFAULT, Modality.TEXT)])
    target_text = cast(TextItem, grid.cells[2][(Role.DEFAULT, Modality.TEXT)])
    assert source_text.meta[TextMeta.LANG] is Lang.ZH
    assert target_text.meta[TextMeta.LANG] is Lang.EN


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
            audio_value=b"encoded-opus",
        )
    ]

    class FakeTorchAudio:
        @staticmethod
        def load(source, **kwargs: Any):
            assert source.read() == b"encoded-opus"
            assert kwargs == {"format": "ogg", "channels_first": True}
            return torch.arange(8, dtype=torch.float32).reshape(2, 4), 24_000

    monkeypatch.setattr(loader, "AnyDataset", _any_dataset(cells))
    monkeypatch.setattr(loader, "_torchaudio", lambda: FakeTorchAudio)

    sample = loader.speaker_grid(root=tmp_path).load().cells[0]
    audio = cast(AudioItem, sample[Role.DEFAULT, Modality.AUDIO])
    waveform, sample_rate = audio.views[AudioView.WAVEFORM]

    assert set(audio.views) == {AudioView.WAVEFORM}
    assert waveform.shape == (2, 4)
    assert sample_rate == 24_000


def test_qwen_tts_speaker_grid_decodes_file_audio_path_string(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"encoded-opus-from-path"
    audio_path = tmp_path / "encoded.ogg"
    audio_path.write_bytes(payload)
    _write_speaker_grid_manifest(tmp_path, ((0, Role.SOURCE, "Vivian"),))
    cells = [
        _flat_speaker_grid_sample(
            "hello",
            source_index=0,
            speaker_id="Vivian",
            audio_view=AudioView.FILE,
            audio_value=str(audio_path),
        )
    ]

    class FakeTorchAudio:
        @staticmethod
        def load(source, **kwargs: Any):
            assert source.read() == payload
            assert kwargs == {"format": "ogg", "channels_first": True}
            return torch.arange(4, dtype=torch.float32).reshape(1, 4), 24_000

    monkeypatch.setattr(loader, "AnyDataset", _any_dataset(cells))
    monkeypatch.setattr(loader, "_torchaudio", lambda: FakeTorchAudio)

    sample = loader.speaker_grid(root=tmp_path).load().cells[0]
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
    monkeypatch.setattr(loader, "AnyDataset", _any_dataset(cells))

    grid = loader.speaker_grid(root=tmp_path).load()

    with pytest.raises(ValueError, match="missing TextMeta.LANG"):
        grid.select(source=0, text=Role.SOURCE, speaker="Vivian").load()


def test_qwen_tts_speaker_grid_codec_view_uses_the_same_selection_contract(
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
            zip(("source", "source", "target", "target"), entries)
        )
    ]
    _write_speaker_grid_manifest(tmp_path, entries)
    monkeypatch.setattr(loader, "AnyDataset", _any_dataset(cells))

    grid = loader.speaker_grid(
        codec=loader.Codec.LONGCAT,
        root=tmp_path,
    ).load()
    cell = grid.select(source=0, text=Role.TARGET, speaker="Vivian").load(
        view=AudioView.LONGCAT
    )

    assert grid.shape == (1, 2, 2)
    assert grid.source_indices == (0,)
    assert grid.text_roles == (Role.SOURCE, Role.TARGET)
    assert cell.text_indices == (1,)
    assert cell.source_indices == (0,)
    assert cell.roles == (Role.TARGET,)
    assert torch.equal(cell.audio.views[AudioView.LONGCAT], torch.tensor([[[[3]]]]))


def test_qwen_tts_speaker_grid_codec_view_uses_unified_loader(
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
            zip(("source", "target"), entries)
        )
    ]
    _write_speaker_grid_manifest(tmp_path, entries)
    monkeypatch.setattr(loader, "AnyDataset", _any_dataset(cells))

    grid = loader.speaker_grid(
        codec=loader.Codec.LONGCAT,
        root=tmp_path,
    ).load()

    assert grid.shape == (1, 2, 1)
    assert grid.source_indices == (0,)
    assert grid.text_roles == (Role.SOURCE, Role.TARGET)


def test_qwen_tts_speaker_grid_loader_requires_manifest(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="speaker-grid manifest does not exist"):
        loader.speaker_grid(root=tmp_path).load()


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
    monkeypatch.setattr(loader, "AnyDataset", _any_dataset([{}, {}]))

    with pytest.raises(ValueError, match="row_specs contains 2 rows, expected 1"):
        loader.speaker_grid(root=tmp_path).load()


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
    value = (
        (torch.ones(1, 2), 24_000)
        if audio_value is None
        else audio_value
    )
    text_meta: dict[TextMeta, object] = {TextMeta.SOURCE_INDEX: source_index}
    if include_language:
        text_meta[TextMeta.LANG] = _role_lang(role) if language is None else language
    return {
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: text, TextView.SPEAKERS: speaker_id},
            meta=text_meta,
        ),
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={audio_view: value}
        ),
    }


class _ParsedCells:
    def __init__(self, cells: list[Any], parse_fn: Any) -> None:
        self.cells = cells
        self.parse_fn = parse_fn

    def __len__(self) -> int:
        return len(self.cells)

    def __getitem__(self, index: int) -> Any:
        row = self.cells[index]
        if self.parse_fn is None:
            return row
        return self.parse_fn(row)


def _any_dataset(cells: list[Any]):
    def dataset(_spec: Any, parse_fn: Any = None) -> _ParsedCells:
        return _ParsedCells(cells, parse_fn)

    return dataset


def _parsed_cells(cells: list[Any], parse_fn: Any) -> _ParsedCells:
    return _ParsedCells(cells, parse_fn)


def _role_lang(role: Role) -> Lang:
    if role is Role.SOURCE:
        return Lang.ZH
    if role is Role.TARGET:
        return Lang.EN
    raise ValueError(f"unsupported role: {role!r}")


def _write_speaker_grid_manifest(
    root: Path,
    entries: tuple[tuple[int, Role, str], ...],
) -> None:
    path = speaker_grid_manifest_path(root)
    lines = [
        json.dumps(
            {
                "flat_index": flat_index,
                "source_index": source_index,
                "role": role.value,
                "speaker_id": speaker_id,
            }
        )
        for flat_index, (source_index, role, speaker_id) in enumerate(entries)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
