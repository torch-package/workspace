from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch
from anydataset.store import DatasetWriter
from anydataset.store.reader import read_store_dataset
from anydataset.types import AudioItem, AudioMeta, AudioView, Modality, Role

from scripts.anydataset_store import audio_duration as migration


@pytest.fixture(autouse=True)
def _anydataset_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset-home"))


def test_waveform_migration_adds_seconds_without_rewriting_payload(tmp_path: Path) -> None:
    store = tmp_path / "waveform"
    DatasetWriter(store, dataset_id="waveform").write(
        [
            {
                (Role.DEFAULT, Modality.AUDIO): AudioItem(
                    views={AudioView.WAVEFORM: (torch.zeros(1, 8), 4)}
                )
            }
        ]
    )
    payload = next((store / "default" / "audio" / "waveform" / "shards").iterdir())
    before = payload.read_bytes()

    summary = migration.migrate(
        migration.Config(
            store=store,
        )
    )

    audio = cast(AudioItem, read_store_dataset(store)[0][Role.DEFAULT, Modality.AUDIO])
    assert audio.meta[AudioMeta.DURATION] == pytest.approx(2.0)
    assert payload.read_bytes() == before
    assert summary["updated_audio_items"] == 1


def test_tokenizer_duration_rebases_from_source_by_sample_id(tmp_path: Path) -> None:
    source = tmp_path / "waveform"
    store = tmp_path / "longcat"
    DatasetWriter(
        source,
        dataset_id="shared",
        provenance=_provenance("waveform-source"),
    ).write(
        [
            {
                (Role.SOURCE, Modality.AUDIO): AudioItem(
                    views={AudioView.WAVEFORM: (torch.zeros(1, 8), 4)},
                    meta={AudioMeta.DURATION: 2.0},
                ),
                (Role.TARGET, Modality.AUDIO): AudioItem(
                    views={AudioView.WAVEFORM: (torch.zeros(1, 3), 2)},
                    meta={AudioMeta.DURATION: 1.5},
                ),
            }
        ]
    )
    DatasetWriter(store, dataset_id="shared").write(
        [
            {
                (Role.SOURCE, Modality.AUDIO): AudioItem(
                    views={
                        AudioView.LONGCAT: {
                            "semantic": torch.zeros(5, 1, dtype=torch.long),
                            "acoustic": torch.zeros(2, 2, dtype=torch.long),
                        }
                    }
                ),
                (Role.TARGET, Modality.AUDIO): AudioItem(
                    views={
                        AudioView.LONGCAT: {
                            "semantic": torch.zeros(10, 1, dtype=torch.long),
                            "acoustic": torch.zeros(4, 2, dtype=torch.long),
                        }
                    }
                ),
            }
        ]
    )

    summary = migration.migrate(
        migration.Config(
            store=store,
            source=source,
            source_id=_universe_id(source),
        )
    )

    sample = read_store_dataset(store)[0]
    source = cast(AudioItem, sample[Role.SOURCE, Modality.AUDIO])
    target = cast(AudioItem, sample[Role.TARGET, Modality.AUDIO])
    assert source.meta[AudioMeta.DURATION] == 2.0
    assert target.meta[AudioMeta.DURATION] == 1.5
    assert summary["updated_audio_items"] == 2


def test_rebase_parser_requires_explicit_source_identity(tmp_path: Path) -> None:
    config = migration.config_from_args(
        migration.parse_args(
            [
                "rebase",
                str(tmp_path),
                str(tmp_path / "source"),
                "--source-id",
                "waveform-v1",
            ]
        )
    )

    assert config.source == tmp_path / "source"
    assert config.source_id == "waveform-v1"


def test_rebase_sample_id_mismatch_keeps_manifest_unchanged(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    sample = {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (torch.zeros(1, 4), 4)},
            meta={AudioMeta.DURATION: 1.0},
        )
    }
    DatasetWriter(
        source,
        dataset_id="source",
        provenance=_provenance("waveform-source"),
    ).write([sample])
    DatasetWriter(target, dataset_id="target").write([sample])
    manifest = target / "samples.parquet"
    before = manifest.read_bytes()

    with pytest.raises(ValueError, match="sample_id mismatch"):
        migration.migrate(
            migration.Config(
                store=target,
                source=source,
                source_id=_universe_id(source),
            )
        )

    assert manifest.read_bytes() == before


def test_rebase_rejects_source_without_logical_universe_identity(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    sample = {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (torch.zeros(1, 4), 4)},
            meta={AudioMeta.DURATION: 1.0},
        )
    }
    DatasetWriter(source, dataset_id="shared").write([sample])
    DatasetWriter(target, dataset_id="shared").write([sample])

    with pytest.raises(ValueError, match="no complete logical universe identity"):
        migration.migrate(
            migration.Config(
                store=target,
                source=source,
                source_id="unverifiable",
            )
        )


def _provenance(prefix: str) -> dict[str, str]:
    return {
        "input_id": f"{prefix}-input",
        "provider_id": f"{prefix}-provider",
        "output_id": f"{prefix}-output",
    }


def _universe_id(root: Path) -> str:
    with read_store_dataset(root, views=()) as dataset:
        identity = dataset.universe_id()
    assert identity is not None
    return identity
