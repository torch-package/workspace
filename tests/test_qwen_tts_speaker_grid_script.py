from __future__ import annotations

import json
from pathlib import Path

import pytest
from anydataset.types import Role

from scripts import prepare_qwen_tts_speaker_grid as speaker_grid


def test_parser_does_not_resolve_default_root_when_output_dirs_are_supplied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_dynamic_home() -> Path:
        raise AssertionError("dynamic_home should not be called.")

    output_dir = tmp_path / "store"
    export_dir = tmp_path / "wavs"
    monkeypatch.setattr(speaker_grid, "dynamic_home", fail_dynamic_home)

    args = speaker_grid.parse_args(
        ["--output-dir", str(output_dir), "--export-dir", str(export_dir)]
    )

    assert args.output_dir == output_dir
    assert args.export_dir == export_dir
    assert args.audio_format == "opus"
    assert args.opus_compression_level == 0.8
    assert args.num_workers == 2
    assert args.prefetch_factor == 2
    assert args.write_workers == 2
    assert args.write_prefetch == 4


def test_writes_default_speaker_grid_manifest(tmp_path: Path) -> None:
    path = speaker_grid.write_speaker_grid_manifest(
        tmp_path,
        text_count=2,
        speaker_ids=("Vivian", "Ryan"),
    )

    entries = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]

    assert entries == [
        {
            "flat_index": 0,
            "source_index": 0,
            "role": Role.DEFAULT.value,
            "speaker_id": "Vivian",
        },
        {
            "flat_index": 1,
            "source_index": 0,
            "role": Role.DEFAULT.value,
            "speaker_id": "Ryan",
        },
        {
            "flat_index": 2,
            "source_index": 1,
            "role": Role.DEFAULT.value,
            "speaker_id": "Vivian",
        },
        {
            "flat_index": 3,
            "source_index": 1,
            "role": Role.DEFAULT.value,
            "speaker_id": "Ryan",
        },
    ]
