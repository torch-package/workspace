from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from anydataset import AnyDataset
from anydataset.dataset import OrderedIndexView
from anydataset.store import DatasetWriter
from anydataset.types import AudioItem, AudioMeta, AudioView, Modality, Role

from scripts.anydataset_store.audio_chunks import (
    ProductionTiming,
    _Waveforms,
    import_common_voice,
    main,
    plan,
    produce,
    select_training,
)
from zhuyin.datasets.audio_chunks import AudioChunks, TrainingSelection


class Samples(list):
    def sample_id(self, index: int) -> str:
        return f"recording-{index}"


def source_store(
    root: Path, *, wrong_duration: bool = False, lengths: list[int] | None = None
) -> Path:
    lengths = lengths if lengths is not None else [800 + i * 80 for i in range(10)]
    samples = Samples(
        [
            {
                (Role.DEFAULT, Modality.AUDIO): AudioItem(
                    views={AudioView.WAVEFORM: (torch.full((1, n), i / 10), 16000)},
                    meta={AudioMeta.DURATION: 5.0 if wrong_duration else n / 16000},
                )
            }
            for i, n in enumerate(lengths)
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


def test_chunk_row_timing_excludes_writer_wait(tmp_path, monkeypatch):
    root = source_store(tmp_path / "source", lengths=[800, 960])
    clock = [0.0]
    monkeypatch.setattr("scripts.anydataset_store.audio_chunks.time.perf_counter", lambda: clock[0])
    timing = ProductionTiming(True)
    with AnyDataset.from_store(root) as source:
        rows = iter(_Waveforms(OrderedIndexView(source, (0, 1)), 16000, timing=timing))
        with timing.measure("store"):
            next(rows)
            clock[0] += 100
            next(rows)
            clock[0] += 100
            with pytest.raises(StopIteration):
                next(rows)
    assert timing.seconds == {
        "row": 0,
        "lookup": 0,
        "payload_normalize": 0,
        "digest": 0,
        "store": 200,
    }
    assert timing.calls == {"row": 2, "lookup": 2, "payload_normalize": 2, "digest": 2, "store": 1}


def test_timing_disabled_does_not_read_clock_and_failures_close_spans(monkeypatch):
    def forbidden():
        raise AssertionError("disabled profile read clock")

    monkeypatch.setattr("scripts.anydataset_store.audio_chunks.time.perf_counter", forbidden)
    disabled = ProductionTiming()
    with disabled.measure("row"):
        pass
    disabled.log("unused", other=("missing",))
    assert (
        disabled.seconds == disabled.calls == disabled.first_seconds == disabled.max_seconds == {}
    )
    clock = [0.0]
    monkeypatch.setattr("scripts.anydataset_store.audio_chunks.time.perf_counter", lambda: clock[0])
    timing = ProductionTiming(True)
    with (
        pytest.raises(ValueError, match="row failed"),
        timing.measure("store"),
        timing.measure("row"),
    ):
        clock[0] += 2
        raise ValueError("row failed")
    assert timing.seconds == {"row": 2, "store": 2}
    assert timing.calls == {"row": 1, "store": 1}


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


def prepared_short_chunk(tmp_path: Path, lengths: list[int] | None = None) -> Path:
    lengths = lengths if lengths is not None else [160, 400, 320, 64480, 399, 560]
    source = source_store(tmp_path / "source", lengths=lengths)
    selection = tmp_path / "source-selection.json"
    plan(source, selection, start=0, rows=len(lengths))
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"source_samples": lengths}))
    root = tmp_path / "chunk"
    produce(selection, root, audit_path=audit)
    return root


def test_training_selection_is_metadata_only_complete_and_source_preserving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = prepared_short_chunk(tmp_path)
    original = {
        p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()
    }

    def forbidden(*args, **kwargs):
        raise AssertionError("training view preparation/open must not access payloads")

    monkeypatch.setattr(AudioItem, "waveform", forbidden)
    monkeypatch.setattr(AnyDataset, "__getitem__", forbidden)
    training = select_training(root, minimum_samples=400)
    assert training.indices == (1, 3, 5)
    assert training.samples == (400, 64480, 560)
    assert training.sample_ids == ("recording-1", "recording-3", "recording-5")
    assert training.source_rows == 6 and training.source_samples == 66319
    assert training.excluded == (
        {"index": 0, "sample_id": "recording-0", "samples": 160, "reason": "below_minimum_samples"},
        {"index": 2, "sample_id": "recording-2", "samples": 320, "reason": "below_minimum_samples"},
        {"index": 4, "sample_id": "recording-4", "samples": 399, "reason": "below_minimum_samples"},
    )
    assert TrainingSelection.load(root / "training.json") == training
    assert select_training(root, minimum_samples=400) == training
    selected = AudioChunks(root).load(minimum_samples=400)
    raw = AudioChunks(root).load()
    try:
        assert len(raw.dataset) == 6 and len(selected.dataset) == 3
        assert raw.identity != selected.identity
        assert (
            selected.identity == hashlib.sha256((root / "training.json").read_bytes()).hexdigest()
        )
        assert selected.dataset.sample_ids(range(3)) == training.sample_ids
        assert selected.unique_hours == 65440 / 16000 / 3600
        assert np.array_equal(np.load(selected.durations), np.array(training.samples) / 16000)
    finally:
        selected.dataset.close()
        raw.dataset.close()
    assert all(
        hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items()
    )
    assert {p.name for p in root.iterdir()} >= {
        "store",
        "receipt.json",
        "audit.json",
        "training.json",
    }


@pytest.mark.parametrize("lengths", [[160, 320, 399], [400]])
def test_training_minimum_boundary_and_empty_publication(
    tmp_path: Path, lengths: list[int]
) -> None:
    root = prepared_short_chunk(tmp_path, lengths)
    if lengths == [400]:
        selected = select_training(root)
        assert selected.samples == (400,) and not selected.excluded
    else:
        with pytest.raises(ValueError, match="no samples meet training minimum"):
            select_training(root)
        assert not (root / "training.json").exists()
        assert not (root / "training-durations.npy").exists()
        raw = AudioChunks(root).load()
        assert len(raw.dataset) == len(lengths)
        raw.dataset.close()


@pytest.mark.parametrize(
    "damage", ["policy", "source", "indices", "ids", "cost", "excluded", "missing", "sidecar"]
)
def test_training_manifest_drift_fails_closed(tmp_path: Path, damage: str) -> None:
    root = prepared_short_chunk(tmp_path)
    select_training(root)
    path = root / "training.json"
    payload = json.loads(path.read_bytes())
    if damage == "policy":
        payload["minimum_samples"] = 399
    elif damage == "source":
        payload["source_receipt_sha256"] = "0" * 64
    elif damage == "indices":
        payload["indices"] = [1, 1, 5]
    elif damage == "ids":
        payload["sample_ids"][0] = "different"
    elif damage == "cost":
        payload["samples"][0] += 1
        payload["source_samples"] += 1
    elif damage == "excluded":
        payload["excluded"][0]["sample_id"] = "different"
    elif damage == "missing":
        payload["excluded"].pop()
    else:
        np.save(root / "training-durations.npy", [1.0, 2.0, 3.0])
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        AudioChunks(root).load(minimum_samples=400)


def test_training_retry_never_overwrites_a_different_policy(tmp_path: Path) -> None:
    root = prepared_short_chunk(tmp_path, [400, 800])
    select_training(root, minimum_samples=400)
    before = (root / "training.json").read_bytes()
    with pytest.raises(FileExistsError, match="differs"):
        select_training(root, minimum_samples=800)
    assert (root / "training.json").read_bytes() == before
    with pytest.raises(ValueError, match="policy"):
        AudioChunks(root).load(minimum_samples=800)


def test_training_rejects_fractional_measured_cost_even_with_updated_receipt(
    tmp_path: Path,
) -> None:
    root = prepared_short_chunk(tmp_path, [400, 800])
    np.save(root / "durations.npy", np.array([400.25, 800]) / 16000)
    selection = json.loads((root / "selection.json").read_bytes())
    selection["durations"][0] = 400.25 / 16000
    (root / "selection.json").write_text(json.dumps(selection))
    receipt = json.loads((root / "receipt.json").read_bytes())
    receipt["selection_sha256"] = hashlib.sha256((root / "selection.json").read_bytes()).hexdigest()
    receipt["durations_sha256"] = hashlib.sha256((root / "durations.npy").read_bytes()).hexdigest()
    receipt["unique_hours"] = 1200.25 / 16000 / 3600
    (root / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="exact measured"):
        select_training(root)
    assert not (root / "training.json").exists()


def test_select_cli_exports_immutable_feed_manifest(tmp_path: Path) -> None:
    root = prepared_short_chunk(tmp_path)
    output = tmp_path / "feed-manifests/chunk-0.json"
    args = ["select", "--chunk", str(root), "--minimum-samples", "400", "--manifest", str(output)]
    main(args)
    assert output.read_bytes() == (root / "training.json").read_bytes()
    main(args)
    output.write_bytes(b"not the manifest")
    with pytest.raises(FileExistsError, match="copy differs"):
        main(args)


def test_producer_opt_in_is_deterministic_and_keeps_raw_receipt(tmp_path: Path) -> None:
    root = prepared_short_chunk(tmp_path)
    base = tmp_path / "source-selection.json"
    new = tmp_path / "selected-chunk"
    produce(base, new, audit_path=tmp_path / "audit.json", minimum_samples=400)
    assert (new / "receipt.json").read_bytes() == (root / "receipt.json").read_bytes()
    select_training(root)
    assert (new / "training.json").read_bytes() == (root / "training.json").read_bytes()
