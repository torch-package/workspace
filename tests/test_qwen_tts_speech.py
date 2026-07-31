from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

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

from zhuyin.datasets import qwen_tts_speech as loader

SCRIPTS_DIR = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import _qwen_tts_speech as workflow  # noqa: E402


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
    assert sample[source_ref].views[TextView.SPEAKERS] == "Vivian"
    assert sample[target_ref].views[TextView.SPEAKERS] == "Ryan"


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
    assert dataset[0][text_ref].views[TextView.SPEAKERS] == "Vivian"
    assert dataset[1][text_ref].views[TextView.SPEAKERS] == "Ryan"
    assert dataset[0][text_ref].meta[TextMeta.SOURCE_INDEX] == 0
    assert dataset[1][text_ref].meta[TextMeta.SOURCE_INDEX] == 0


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
    assert requirement.meta == frozenset({TextMeta.SOURCE_INDEX})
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


def test_qwen_tts_speaker_grid_loader_returns_generic_grid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flat = [{}, {}, {}, {}, {}, {}, {}, {}]
    calls: list[Any] = []
    _write_role_speaker_manifest(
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

    def fake_dataset(spec: Any):
        calls.append(spec)
        return flat

    monkeypatch.setattr(loader, "AnyDataset", fake_dataset)

    dataset = loader.qwen_tts_speaker_grid(
        root=tmp_path,
        split="dev",
    )

    assert isinstance(dataset, SpeakerAudioGrid)
    assert dataset.shape == (4, 2)
    assert dataset.speaker_ids == ("Vivian", "Ryan")
    assert dataset.source_indices == (0, 0, 1, 1)
    assert dataset.roles == (Role.SOURCE, Role.TARGET, Role.SOURCE, Role.TARGET)
    assert len(dataset.cells) == len(flat)
    assert calls[0].path == str(tmp_path)
    assert calls[0].split == "dev"


def test_qwen_tts_speaker_grid_loader_rejects_reordered_speakers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_role_speaker_manifest(
        tmp_path,
        (
            (0, Role.SOURCE, "Vivian"),
            (0, Role.SOURCE, "Ryan"),
            (0, Role.TARGET, "Ryan"),
            (0, Role.TARGET, "Vivian"),
        ),
    )
    monkeypatch.setattr(loader, "AnyDataset", lambda _spec: [{}, {}, {}, {}])

    with pytest.raises(ValueError, match=r"expected \('Vivian', 'Ryan'\)"):
        loader.qwen_tts_speaker_grid(root=tmp_path)


def test_qwen_tts_speaker_grid_column_preserves_wmt_rows(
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
        _flat_role_speaker_sample(
            text,
            source_index=source_index,
            speaker_id=speaker_id,
        )
        for text, (source_index, _role, speaker_id) in zip(texts, entries)
    ]
    _write_role_speaker_manifest(tmp_path, entries)
    monkeypatch.setattr(loader, "AnyDataset", lambda _spec: cells)

    grid = loader.qwen_tts_speaker_grid(root=tmp_path)
    block = grid.select(speaker="Vivian").load()

    assert block.text_indices == (0, 1, 2, 3)
    assert block.source_indices == (0, 0, 1, 1)
    assert block.roles == (Role.SOURCE, Role.TARGET, Role.SOURCE, Role.TARGET)
    assert block.texts == ("你好", "hello", "世界", "world")
    assert block.speaker_ids == ("Vivian",)
    assert grid.cells[0][(Role.DEFAULT, Modality.TEXT)].meta[TextMeta.LANG] is Lang.ZH
    assert grid.cells[2][(Role.DEFAULT, Modality.TEXT)].meta[TextMeta.LANG] is Lang.EN


def test_qwen_tts_speaker_grid_decodes_file_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_role_speaker_manifest(tmp_path, ((0, Role.SOURCE, "Vivian"),))
    cells = [
        _flat_role_speaker_sample(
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

    monkeypatch.setattr(loader, "AnyDataset", lambda _spec: cells)
    monkeypatch.setattr(loader, "_torchaudio", lambda: FakeTorchAudio)

    sample = loader.qwen_tts_speaker_grid(root=tmp_path).cells[0]
    audio = sample[Role.DEFAULT, Modality.AUDIO]
    waveform, sample_rate = audio.views[AudioView.WAVEFORM]

    assert set(audio.views) == {AudioView.WAVEFORM}
    assert waveform.shape == (2, 4)
    assert sample_rate == 24_000


def test_qwen_tts_speaker_grid_loader_rejects_conflicting_language(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = (
        (0, Role.SOURCE, "Vivian"),
        (0, Role.SOURCE, "Ryan"),
    )
    cells = [
        _flat_role_speaker_sample(
            "hello",
            source_index=0,
            speaker_id=speaker_id,
            language=Lang.EN,
        )
        for _, _, speaker_id in entries
    ]
    _write_role_speaker_manifest(tmp_path, entries)
    monkeypatch.setattr(loader, "AnyDataset", lambda _spec: cells)

    grid = loader.qwen_tts_speaker_grid(root=tmp_path)

    with pytest.raises(ValueError, match="conflicts with manifest role 'source'"):
        grid.cells[0]


def test_qwen_tts_codec_grid_uses_the_same_selection_contract(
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
        _flat_role_speaker_sample(
            text,
            source_index=source_index,
            speaker_id=speaker_id,
            audio_view=AudioView.LONGCAT,
            audio_value=torch.tensor([[index + 1]]),
        )
        for index, (text, (source_index, _role, speaker_id)) in enumerate(
            zip(("source", "source", "target", "target"), entries)
        )
    ]
    _write_role_speaker_manifest(tmp_path, entries)
    monkeypatch.setattr(loader, "AnyDataset", lambda _spec: cells)

    grid = loader.qwen_tts_speaker_codec_grid(
        codec=loader.QwenCodec.LONGCAT,
        root=tmp_path,
    )
    block = grid.select(speaker="Vivian").load(view=AudioView.LONGCAT)

    assert block.text_indices == (0, 1)
    assert block.source_indices == (0, 0)
    assert block.roles == (Role.SOURCE, Role.TARGET)
    assert block.texts == ("source", "target")
    assert torch.equal(
        block.audio.views[AudioView.LONGCAT],
        torch.tensor([[[[1]]], [[[3]]]]),
    )


def test_qwen_tts_speaker_grid_loader_requires_role_speaker_manifest(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="role-speaker manifest does not exist"):
        loader.qwen_tts_speaker_grid(root=tmp_path)


def test_qwen_tts_speaker_grid_loader_validates_manifest_store_length(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_role_speaker_manifest(
        tmp_path,
        (
            (0, Role.SOURCE, "Vivian"),
            (0, Role.SOURCE, "Ryan"),
            (0, Role.TARGET, "Vivian"),
            (0, Role.TARGET, "Ryan"),
        ),
    )
    monkeypatch.setattr(loader, "AnyDataset", lambda _spec: [{}, {}])

    with pytest.raises(ValueError, match="row_specs contains 2 rows, expected 1"):
        loader.qwen_tts_speaker_grid(root=tmp_path)


def _flat_role_speaker_sample(
    text: str,
    *,
    source_index: int,
    speaker_id: str,
    audio_view: AudioView = AudioView.WAVEFORM,
    audio_value: object | None = None,
    language: Lang | None = None,
) -> dict[tuple[Role, Modality], TextItem | AudioItem]:
    value = (
        (torch.ones(1, 2), 24_000)
        if audio_value is None
        else audio_value
    )
    text_meta: dict[TextMeta, object] = {TextMeta.SOURCE_INDEX: source_index}
    if language is not None:
        text_meta[TextMeta.LANG] = language
    return {
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: text, TextView.SPEAKERS: speaker_id},
            meta=text_meta,
        ),
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={audio_view: value}
        ),
    }


def _write_role_speaker_manifest(
    root: Path,
    entries: tuple[tuple[int, Role, str], ...],
) -> None:
    path = root / "role_speaker_manifest.jsonl"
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
