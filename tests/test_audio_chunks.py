from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from anydataset import AnyDataset
from anydataset.store import DatasetWriter
from anydataset.types import AudioItem, AudioMeta, AudioView, Modality, Role

from scripts.anydataset_store.audio_chunks import import_common_voice, plan, produce
from zhuyin.datasets.audio_chunks import AudioChunks


class Samples(list):
    def sample_id(self, index: int) -> str:
        return f"recording-{index}"


def source_store(root: Path, *, wrong_duration: bool = False) -> Path:
    samples = Samples(
        [
            {
                (Role.DEFAULT, Modality.AUDIO): AudioItem(
                    views={AudioView.WAVEFORM: (torch.full((1, 800 + i * 80), i / 10), 16000)},
                    meta={AudioMeta.DURATION: 5.0 if wrong_duration else (800 + i * 80) / 16000},
                )
            }
            for i in range(10)
        ]
    )
    DatasetWriter(
        root, provenance={"input_id": "real-ids", "provider_id": "test", "output_id": "waveform"}
    ).write(samples)
    return root


def test_roundtrip_preserves_selected_ids_signal_and_measured_costs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = source_store(tmp_path / "source")
    selection_path = tmp_path / "selection.json"
    selection = plan(source, selection_path, start=2, rows=3)
    receipt = produce(selection_path, tmp_path / "chunk")
    assert receipt["selection_sha256"] == hashlib.sha256(selection_path.read_bytes()).hexdigest()
    # Opening is metadata-only: no waveform accessor is allowed in this phase.
    original = AudioItem.waveform

    def forbidden(*args, **kwargs):
        raise AssertionError("payload decoded while opening chunk")

    monkeypatch.setattr(AudioItem, "waveform", forbidden)
    prepared = AudioChunks(tmp_path / "chunk").load()
    monkeypatch.setattr(AudioItem, "waveform", original)
    try:
        assert (
            prepared.dataset.sample_ids(range(3))
            == selection.sample_ids
            == ("recording-2", "recording-3", "recording-4")
        )
        assert prepared.unique_hours == pytest.approx(selection.unique_hours)
        item = prepared.dataset[0][Role.DEFAULT, Modality.AUDIO]
        assert isinstance(item, AudioItem)
        waveform, rate = item.waveform()
        assert rate == 16000 and waveform.shape == (1, 960)
        torch.testing.assert_close(waveform, torch.full((1, 960), 0.2))
    finally:
        prepared.dataset.close()


@pytest.mark.parametrize("damage", ["selection", "durations", "receipt", "store"])
def test_inconsistent_or_unpublished_chunk_rejected(tmp_path: Path, damage: str) -> None:
    source = source_store(tmp_path / "source")
    selection = tmp_path / "selection.json"
    plan(source, selection, start=0, rows=2)
    output = tmp_path / "chunk"
    produce(selection, output)
    if damage == "selection":
        (output / "selection.json").write_bytes(selection.read_bytes() + b" ")
    elif damage == "durations":
        with (output / "durations.npy").open("ab") as stream:
            stream.write(b"broken")
    elif damage == "receipt":
        (output / "receipt.json").unlink()
    else:
        payload = json.loads((output / "receipt.json").read_text())
        payload["store_identity"] = "changed"
        (output / "receipt.json").write_text(json.dumps(payload))
    with pytest.raises((ValueError, FileNotFoundError)):
        AudioChunks(output).load()


def test_failed_production_does_not_publish_and_never_overwrites(tmp_path: Path) -> None:
    source = source_store(tmp_path / "source", wrong_duration=True)
    selection = tmp_path / "selection.json"
    plan(source, selection, start=0, rows=2)
    with pytest.raises(ValueError, match="duration mismatch"):
        produce(selection, tmp_path / "chunk")
    assert not (tmp_path / "chunk" / "receipt.json").exists()
    with pytest.raises(FileExistsError):
        plan(source, selection, start=2, rows=2)


def test_plan_reads_only_bounded_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = source_store(tmp_path / "source")

    def forbidden(*args, **kwargs):
        raise AssertionError("planning decoded audio")

    monkeypatch.setattr(AudioItem, "waveform", forbidden)
    selection = plan(source, tmp_path / "selection.json", start=7, rows=2)
    assert selection.sample_ids == ("recording-7", "recording-8")


def test_bounded_common_voice_import_preserves_ids_and_measures_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zhuyin.datasets.common_voice import CommonVoice

    source = source_store(tmp_path / "source", wrong_duration=True)
    monkeypatch.setattr(CommonVoice, "freeze", lambda self: self)
    monkeypatch.setattr(CommonVoice, "load", lambda self: AnyDataset.from_store(source))
    output = import_common_voice(tmp_path / "bounded", start=3, rows=2)
    with AnyDataset.from_store(output) as dataset:
        assert len(dataset) == 2
        assert dataset.sample_ids(range(2)) == ("recording-3", "recording-4")
        item = dataset[0][Role.DEFAULT, Modality.AUDIO]
        assert isinstance(item, AudioItem)
        assert item.duration() == 1040 / 16000
    with pytest.raises(FileExistsError):
        import_common_voice(output, start=3, rows=2)
