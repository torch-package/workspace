from __future__ import annotations

import errno
import json
from pathlib import Path

import pytest
import torch
from anydataset.dataset import MapStyleABC, OrderedIndexView
from anydataset.store import DatasetWriter, ItemMetadataPatch, patch_item_metadata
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
from zhuyin.datasets.wmt19 import (
    LoadedQwenSpeakerGrid,
    SpeakerGridTokenizer,
    qwen_speaker_grid,
)
from zhuyin.datasets.wmt19 import (
    _qwen_tts_selection as artifact,
)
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
    grid = LoadedQwenSpeakerGrid(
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
    grid = LoadedQwenSpeakerGrid(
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


def test_grid_selection_publish_propagates_parent_fsync_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _write_grid_store(tmp_path / "grid", durations=(1.0,) * 8)
    raw = qwen_speaker_grid(root=root).load()
    output = artifact.selection_dir(root, _REVISION, "train")
    real_fsync = workflow._fsync_directory

    def fail_parent_fsync(path: Path) -> None:
        if path == output.parent:
            raise OSError("selection parent fsync failed")
        real_fsync(path)

    monkeypatch.setattr(workflow, "_fsync_directory", fail_parent_fsync)

    with pytest.raises(OSError, match="selection parent fsync failed"):
        workflow.publish_max_duration_selection(
            root,
            raw,
            revision=_REVISION,
            split="train",
            max_duration_seconds=10.0,
        )

    assert output.is_dir()


@pytest.mark.parametrize("conflict_errno", (errno.EEXIST, errno.ENOTEMPTY))
def test_publish_directory_recognizes_platform_directory_conflicts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    conflict_errno: int,
) -> None:
    staged = tmp_path / "staged"
    output = tmp_path / "published"
    staged.mkdir()
    output.mkdir()

    def conflict(_self: Path, _target: Path) -> Path:
        raise OSError(conflict_errno, "simulated directory publish conflict")

    monkeypatch.setattr(Path, "rename", conflict)

    with pytest.raises(workflow._PublishConflict):
        workflow._publish_directory(staged, output)


@pytest.mark.parametrize("failure_errno", (errno.EACCES, errno.EXDEV))
def test_publish_directory_propagates_non_conflict_rename_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_errno: int,
) -> None:
    staged = tmp_path / "staged"
    output = tmp_path / "published"
    staged.mkdir()
    output.mkdir()

    def fail(_self: Path, _target: Path) -> Path:
        raise OSError(failure_errno, "simulated directory rename failure")

    monkeypatch.setattr(Path, "rename", fail)

    with pytest.raises(OSError) as raised:
        workflow._publish_directory(staged, output)

    assert raised.value.errno == failure_errno


def test_grid_filter_none_is_noop_and_missing_revision_fails(tmp_path: Path) -> None:
    root = _write_grid_store(tmp_path / "grid", durations=(1.0,) * 8)

    grid = qwen_speaker_grid(root=root).filter(None).load()

    assert grid.source_indices == (10, 30)
    assert grid.cells.indices == tuple(range(8))
    with pytest.raises(FileNotFoundError, match="is not published"):
        qwen_speaker_grid(root=root).filter("missing").load()


def test_grid_selection_cannot_be_published_from_tokenizer_store(tmp_path: Path) -> None:
    root = _write_grid_store(
        tmp_path / "longcat-grid",
        durations=(1.0, 2.0, 3.0, 4.0, 5.0, 12.0, 7.0, 8.0),
        audio_view=AudioView.LONGCAT,
    )
    raw = qwen_speaker_grid(
        root=root,
        tokenizer=SpeakerGridTokenizer.LONGCAT,
    ).load()
    with pytest.raises(ValueError, match="canonical waveform/file store"):
        workflow.publish_max_duration_selection(
            root,
            raw,
            revision=_REVISION,
            split="train",
            max_duration_seconds=10.0,
        )


def test_grid_selection_cli_has_no_tokenizer_publish_mode() -> None:
    with pytest.raises(SystemExit):
        workflow.parse_args(
            [
                "--revision",
                _REVISION,
                "--max-duration-seconds",
                "10",
                "--tokenizer",
                "longcat",
            ]
        )


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_grid_selection_cli_rejects_invalid_max_duration(value: str) -> None:
    with pytest.raises(SystemExit):
        workflow.parse_args(
            [
                "--revision",
                _REVISION,
                "--max-duration-seconds",
                value,
            ]
        )


def test_grid_selection_rebases_source_membership_by_sample_id(tmp_path: Path) -> None:
    waveform = _write_grid_store(
        tmp_path / "waveform-grid",
        durations=(1.0, 2.0, 3.0, 4.0, 5.0, 12.0, 7.0, 8.0),
        provenance={
            "input_id": "grid-source",
            "provider_id": "qwen-waveform",
            "output_id": "waveform",
        },
    )
    raw = qwen_speaker_grid(root=waveform).load()
    output, _selection = workflow.publish_max_duration_selection(
        waveform,
        raw,
        revision=_REVISION,
        split="train",
        max_duration_seconds=10.0,
    )
    manifest, _sources, _audit = artifact.read(
        waveform,
        revision=_REVISION,
        split="train",
    )
    tokenizer = _write_grid_store(
        tmp_path / "tokenizer-grid",
        durations=(1.0, 2.0, 3.0, 4.0, 5.0, 12.0, 7.0, 8.0),
        audio_view=AudioView.LONGCAT,
        provenance={
            "input_id": manifest["store"]["universe_id"],
            "provider_id": "longcat",
            "output_id": "longcat",
        },
    )
    target_grid = qwen_speaker_grid(
        root=tokenizer,
        tokenizer=SpeakerGridTokenizer.LONGCAT,
    ).load()
    target = workflow.attach(
        waveform,
        tokenizer,
        target_grid,
        revision=_REVISION,
        split="train",
    )

    selected = (
        qwen_speaker_grid(root=tokenizer, tokenizer=SpeakerGridTokenizer.LONGCAT)
        .filter(_REVISION)
        .load()
    )

    assert output != target
    assert not target.is_symlink()
    assert (target / artifact.MANIFEST_FILE).read_bytes() == (
        output / artifact.MANIFEST_FILE
    ).read_bytes()
    assert selected.source_indices == (10,)
    assert selected.cells.indices == (0, 1, 2, 3)


def test_grid_selection_repeated_attach_verifies_identical_content(tmp_path: Path) -> None:
    waveform = _write_grid_store(tmp_path / "waveform-grid", durations=(1.0,) * 8)
    raw = qwen_speaker_grid(root=waveform).load()
    workflow.publish_max_duration_selection(
        waveform,
        raw,
        revision=_REVISION,
        split="train",
        max_duration_seconds=10.0,
    )
    manifest, _sources, _audit = artifact.read(
        waveform,
        revision=_REVISION,
        split="train",
    )
    tokenizer = _write_grid_store(
        tmp_path / "tokenizer-grid",
        durations=(1.0,) * 8,
        audio_view=AudioView.LONGCAT,
        provenance={
            "input_id": manifest["store"]["universe_id"],
            "provider_id": "longcat",
            "output_id": "longcat",
        },
    )
    target_grid = qwen_speaker_grid(
        root=tokenizer,
        tokenizer=SpeakerGridTokenizer.LONGCAT,
    ).load()

    first = workflow.attach(
        waveform,
        tokenizer,
        target_grid,
        revision=_REVISION,
        split="train",
    )
    second = workflow.attach(
        waveform,
        tokenizer,
        target_grid,
        revision=_REVISION,
        split="train",
    )

    assert second == first


def test_grid_selection_attach_propagates_parent_fsync_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waveform = _write_grid_store(tmp_path / "waveform-grid", durations=(1.0,) * 8)
    raw = qwen_speaker_grid(root=waveform).load()
    workflow.publish_max_duration_selection(
        waveform,
        raw,
        revision=_REVISION,
        split="train",
        max_duration_seconds=10.0,
    )
    manifest, _sources, _audit = artifact.read(
        waveform,
        revision=_REVISION,
        split="train",
    )
    tokenizer = _write_grid_store(
        tmp_path / "tokenizer-grid",
        durations=(1.0,) * 8,
        audio_view=AudioView.LONGCAT,
        provenance={
            "input_id": manifest["store"]["universe_id"],
            "provider_id": "longcat",
            "output_id": "longcat",
        },
    )
    target_grid = qwen_speaker_grid(
        root=tokenizer,
        tokenizer=SpeakerGridTokenizer.LONGCAT,
    ).load()
    output = artifact.selection_dir(tokenizer, _REVISION, "train")
    real_fsync = workflow._fsync_directory

    def fail_parent_fsync(path: Path) -> None:
        if path == output.parent:
            raise OSError("attachment parent fsync failed")
        real_fsync(path)

    monkeypatch.setattr(workflow, "_fsync_directory", fail_parent_fsync)

    with pytest.raises(OSError, match="attachment parent fsync failed"):
        workflow.attach(
            waveform,
            tokenizer,
            target_grid,
            revision=_REVISION,
            split="train",
        )

    assert output.is_dir()


def test_grid_selection_rejects_non_child_tokenizer_store(tmp_path: Path) -> None:
    waveform = _write_grid_store(tmp_path / "waveform-grid", durations=(1.0,) * 8)
    raw = qwen_speaker_grid(root=waveform).load()
    workflow.publish_max_duration_selection(
        waveform,
        raw,
        revision=_REVISION,
        split="train",
        max_duration_seconds=10.0,
    )
    tokenizer = _write_grid_store(
        tmp_path / "tokenizer-grid",
        durations=(1.0,) * 8,
        audio_view=AudioView.LONGCAT,
        provenance={
            "input_id": "another-waveform-universe",
            "provider_id": "longcat",
            "output_id": "longcat",
        },
    )
    target_grid = qwen_speaker_grid(
        root=tokenizer,
        tokenizer=SpeakerGridTokenizer.LONGCAT,
    ).load()

    with pytest.raises(ValueError, match="direct tokenizer child"):
        workflow.attach(
            waveform,
            tokenizer,
            target_grid,
            revision=_REVISION,
            split="train",
        )
    assert not artifact.selection_dir(tokenizer, _REVISION, "train").exists()


def test_grid_selection_attach_rejects_canonical_source_as_target(tmp_path: Path) -> None:
    root = _write_grid_store(tmp_path / "grid", durations=(1.0,) * 8)
    raw = qwen_speaker_grid(root=root).load()
    workflow.publish_max_duration_selection(
        root,
        raw,
        revision=_REVISION,
        split="train",
        max_duration_seconds=10.0,
    )

    with pytest.raises(ValueError, match="direct tokenizer child"):
        workflow.attach(
            root,
            root,
            raw,
            revision=_REVISION,
            split="train",
        )


def test_grid_selection_rejects_duration_metadata_drift(tmp_path: Path) -> None:
    root = _write_grid_store(tmp_path / "grid", durations=(1.0,) * 8)
    raw = qwen_speaker_grid(root=root).load()
    workflow.publish_max_duration_selection(
        root,
        raw,
        revision=_REVISION,
        split="train",
        max_duration_seconds=10.0,
    )
    raw.close()
    patch_item_metadata(
        root,
        (
            ItemMetadataPatch(
                sample_id="wmt19-10:source:vivian",
                sample_index=0,
                ref=(Role.DEFAULT, Modality.AUDIO),
                values={AudioMeta.DURATION.value: 2.0},
            ),
        ),
        on_mismatch="overwrite",
    )

    with pytest.raises(ValueError, match="duration_sha256 mismatch"):
        qwen_speaker_grid(root=root).filter(_REVISION).load()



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
    with pytest.raises(ValueError, match="unsupported.*schema_version"):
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


def test_grid_selection_schema_v1_requires_a_new_revision(tmp_path: Path) -> None:
    root = _write_grid_store(tmp_path / "grid", durations=(1.0,) * 8)
    output = artifact.selection_dir(root, _REVISION, "train")
    output.mkdir(parents=True)
    (output / artifact.READY_FILE).write_text("ready\n", encoding="utf-8")
    (output / artifact.MANIFEST_FILE).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset": "qwen_tts_speaker_grid",
                "revision": _REVISION,
                "split": "train",
                "store": {},
                "grid": {},
                "policy": {},
                "selection": {},
                "audit": {},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="cannot be loaded or overwritten.*new revision"):
        workflow.publish_max_duration_selection(
            root,
            qwen_speaker_grid(root=root).load(),
            revision=_REVISION,
            split="train",
            max_duration_seconds=10.0,
        )


def _write_grid_store(
    root: Path,
    *,
    durations: tuple[float, ...],
    audio_view: AudioView = AudioView.WAVEFORM,
    provenance: dict[str, str] | None = None,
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
    DatasetWriter(
        root,
        dataset_id="wmt19.qwen_tts.selection.unit",
        split="train",
        provenance=provenance
        or {
            "input_id": "grid-source",
            "provider_id": "qwen-waveform",
            "output_id": audio_view.value,
        },
    ).write(_SampleCells(samples))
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


class _SampleCells(MapStyleABC):
    def __init__(self, samples: list[Sample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Sample:
        return self.samples[index]

    def sample_id(self, index: int) -> str:
        source_position, cell = divmod(index, 4)
        role_position, speaker_position = divmod(cell, 2)
        source_id = ("wmt19-10", "wmt19-30")[source_position]
        role = (Role.SOURCE, Role.TARGET)[role_position]
        speaker = ("vivian", "ryan")[speaker_position]
        return f"{source_id}:{role.value}:{speaker}"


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
