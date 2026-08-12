from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from anydataset.dataset import MapStyleABC, OrderedIndexView
from anydataset.store import DatasetWriter
from anydataset.store.manifest.schema import SampleManifestEntry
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

from scripts.wmt19.qwen_tts import speaker_grid_selection as workflow
from zhuyin.datasets.wmt19 import SpeakerGridTokenizer, qwen_speaker_grid
from zhuyin.datasets.wmt19 import _qwen_tts_selection as artifact
from zhuyin.datasets.wmt19._qwen_speaker_grid import _LoadedQwenSpeakerGrid
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    SpeakerGridRow,
    speaker_grid_manifest_path,
)

_REVISION = "max-duration-v1"


@pytest.fixture(autouse=True)
def _anydataset_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset-home"))


class _CostCells(MapStyleABC):
    def __init__(self, durations: tuple[float, ...]) -> None:
        self.rows = tuple(_cost_row(index, duration) for index, duration in enumerate(durations))
        self.cost_indices: list[int] = []
        self.payload_reads: list[int] = []

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Sample:
        self.payload_reads.append(index)
        raise AssertionError("duration selection must not read payloads")

    def cost_row(self, index: int) -> SampleManifestEntry:
        self.cost_indices.append(index)
        return self.rows[index]


def test_select_sources_by_max_duration_uses_cost_rows_and_rejects_whole_source() -> None:
    cells = _CostCells((1.0, 2.0, 3.0, 4.0, 5.0, 12.0, 7.0, 8.0))
    grid = _LoadedQwenSpeakerGrid(
        cells,
        speaker_ids=("vivian", "ryan"),
        row_specs=(
            SpeakerGridRow(10, Role.SOURCE),
            SpeakerGridRow(10, Role.TARGET),
            SpeakerGridRow(30, Role.SOURCE),
            SpeakerGridRow(30, Role.TARGET),
        ),
        text_ref=(Role.DEFAULT, Modality.TEXT),
        audio_ref=(Role.DEFAULT, Modality.AUDIO),
    )

    selection = workflow.select_sources_by_max_duration(
        grid,
        max_duration_seconds=10.0,
    )

    assert selection.source_indices == (10,)
    assert selection.rejected_source_indices == (30,)
    assert selection.total_cell_count == 8
    assert selection.max_observed_duration_seconds == 12.0
    assert selection.audit()["counts"] == {
        "total_sources": 2,
        "selected_sources": 1,
        "rejected_sources": 1,
        "total_cells": 8,
        "anomalous_cells": 1,
    }
    assert selection.anomalies[0].flat_index == 5
    assert selection.anomalies[0].source_index == 30
    assert selection.anomalies[0].role == "source"
    assert selection.anomalies[0].speaker_id == "ryan"
    assert cells.cost_indices == list(range(8))
    assert cells.payload_reads == []


def test_grid_subset_can_represent_an_empty_selection() -> None:
    cells = _CostCells((1.0, 2.0, 3.0, 4.0))
    grid = _LoadedQwenSpeakerGrid(
        cells,
        speaker_ids=("vivian", "ryan"),
        row_specs=(
            SpeakerGridRow(10, Role.SOURCE),
            SpeakerGridRow(10, Role.TARGET),
        ),
        text_ref=(Role.DEFAULT, Modality.TEXT),
        audio_ref=(Role.DEFAULT, Modality.AUDIO),
    )

    selected = grid.subset(())

    assert len(selected) == 0
    assert selected.shape == (0, 0, 2)
    assert selected.source_indices == ()
    assert selected.cells.indices == ()


def test_publish_and_load_select_complete_source_rectangle(tmp_path: Path) -> None:
    root = _write_grid_store(
        tmp_path / "grid",
        durations=(1.0, 2.0, 3.0, 4.0, 5.0, 12.0, 7.0, 8.0),
    )
    raw = qwen_speaker_grid(root=root).filter(None).load()

    output, selection = workflow.publish_max_duration_selection(
        root,
        raw,
        revision=_REVISION,
        split="train",
        max_duration_seconds=10.0,
    )
    selected = qwen_speaker_grid(root=root).filter(_REVISION).load()

    assert output == artifact.selection_dir(root, _REVISION, "train")
    assert selection.source_indices == (10,)
    assert raw.shape == (2, 2, 2)
    assert selected.shape == (1, 2, 2)
    assert selected.source_indices == (10,)
    assert selected.text_roles == (Role.SOURCE, Role.TARGET)
    assert selected.speaker_ids == ("vivian", "ryan")
    assert isinstance(selected.cells, OrderedIndexView)
    assert selected.cells.indices == (0, 1, 2, 3)
    assert tuple(row.source_index for row in selected.row_specs) == (10, 10)


def test_grid_filter_none_is_noop_and_missing_revision_fails(tmp_path: Path) -> None:
    root = _write_grid_store(tmp_path / "grid", durations=(1.0,) * 8)

    grid = qwen_speaker_grid(root=root).filter(None).load()

    assert grid.source_indices == (10, 30)
    assert grid.cells.indices == tuple(range(8))
    with pytest.raises(FileNotFoundError, match="is not published"):
        qwen_speaker_grid(root=root).filter("missing").load()


def test_grid_selection_applies_to_tokenizer_store(tmp_path: Path) -> None:
    root = _write_grid_store(
        tmp_path / "longcat-grid",
        durations=(1.0, 2.0, 3.0, 4.0, 5.0, 12.0, 7.0, 8.0),
        audio_view=AudioView.LONGCAT,
    )
    raw = qwen_speaker_grid(
        root=root,
        tokenizer=SpeakerGridTokenizer.LONGCAT,
    ).load()
    workflow.publish_max_duration_selection(
        root,
        raw,
        revision=_REVISION,
        split="train",
        max_duration_seconds=10.0,
    )

    selected = (
        qwen_speaker_grid(root=root, tokenizer=SpeakerGridTokenizer.LONGCAT)
        .filter(_REVISION)
        .load()
    )

    assert selected.shape == (1, 2, 2)
    assert selected.source_indices == (10,)
    assert isinstance(selected.cells, OrderedIndexView)


def test_grid_selection_rejects_tampered_speaker_manifest(tmp_path: Path) -> None:
    root = _write_grid_store(tmp_path / "grid", durations=(1.0,) * 8)
    raw = qwen_speaker_grid(root=root).load()
    workflow.publish_max_duration_selection(
        root,
        raw,
        revision=_REVISION,
        split="train",
        max_duration_seconds=10.0,
    )
    manifest_path = speaker_grid_manifest_path(root)
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8").replace("vivian", "vivian-v2"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match speaker_grid_manifest"):
        qwen_speaker_grid(root=root).filter(_REVISION).load()


def test_grid_selection_rejects_tampered_audit(tmp_path: Path) -> None:
    root = _write_grid_store(tmp_path / "grid", durations=(1.0,) * 8)
    raw = qwen_speaker_grid(root=root).load()
    output, _selection = workflow.publish_max_duration_selection(
        root,
        raw,
        revision=_REVISION,
        split="train",
        max_duration_seconds=10.0,
    )
    (output / artifact.AUDIT_FILE).write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="audit checksum mismatch"):
        qwen_speaker_grid(root=root).filter(_REVISION).load()


def test_grid_selection_revision_is_immutable(tmp_path: Path) -> None:
    root = _write_grid_store(tmp_path / "grid", durations=(1.0,) * 8)
    raw = qwen_speaker_grid(root=root).load()
    workflow.publish_max_duration_selection(
        root,
        raw,
        revision=_REVISION,
        split="train",
        max_duration_seconds=10.0,
    )

    with pytest.raises(FileExistsError, match="different content"):
        workflow.publish_max_duration_selection(
            root,
            raw,
            revision=_REVISION,
            split="train",
            max_duration_seconds=0.5,
        )


def test_grid_selection_schema_rejects_boolean_version() -> None:
    with pytest.raises(ValueError, match="schema_version mismatch"):
        artifact.validate_manifest(
            {
                "schema_version": True,
                "dataset": "qwen_tts_speaker_grid",
                "revision": "revision",
                "split": "train",
                "store": {},
                "grid": {},
                "policy": {},
                "selection": {},
                "audit": {},
            }
        )


def _write_grid_store(
    root: Path,
    *,
    durations: tuple[float, ...],
    audio_view: AudioView = AudioView.WAVEFORM,
) -> Path:
    entries = (
        (10, Role.SOURCE, "vivian"),
        (10, Role.SOURCE, "ryan"),
        (10, Role.TARGET, "vivian"),
        (10, Role.TARGET, "ryan"),
        (30, Role.SOURCE, "vivian"),
        (30, Role.SOURCE, "ryan"),
        (30, Role.TARGET, "vivian"),
        (30, Role.TARGET, "ryan"),
    )
    samples = [
        _cell(
            source_index=source_index,
            role=role,
            speaker_id=speaker_id,
            duration=duration,
            audio_view=audio_view,
        )
        for (source_index, role, speaker_id), duration in zip(
            entries, durations, strict=True
        )
    ]
    DatasetWriter(root, dataset_id="wmt19.qwen_tts.selection.unit", split="train").write(samples)
    lines = [
        json.dumps(
            {
                "flat_index": flat_index,
                "source_index": source_index,
                "role": role.value,
                "speaker_id": speaker_id,
            },
            sort_keys=True,
        )
        for flat_index, (source_index, role, speaker_id) in enumerate(entries)
    ]
    speaker_grid_manifest_path(root).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    return root


def _cell(
    *,
    source_index: int,
    role: Role,
    speaker_id: str,
    duration: float,
    audio_view: AudioView,
) -> Sample:
    audio_value: object = (
        (torch.ones(1, 4), 24_000)
        if audio_view is AudioView.WAVEFORM
        else torch.ones(2, 1, dtype=torch.long)
    )
    return {
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: role.value, TextView.SPEAKERS: speaker_id},
            meta={
                TextMeta.SOURCE_INDEX: source_index,
                TextMeta.LANG: Lang.ZH if role is Role.SOURCE else Lang.EN,
            },
        ),
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={audio_view: audio_value},
            meta={
                AudioMeta.DURATION: duration,
                AudioMeta.SPEAKER_ID: speaker_id,
            },
        ),
    }


def _cost_row(index: int, duration: float) -> SampleManifestEntry:
    return SampleManifestEntry(
        sample_id=f"sample-{index}",
        sample_index=index,
        items=(
            (
                (Role.DEFAULT, Modality.AUDIO),
                {AudioMeta.DURATION.value: duration},
            ),
        ),
    )
