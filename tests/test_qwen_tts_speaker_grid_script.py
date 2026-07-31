from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import pytest
from anydataset.types import Role

SCRIPTS_DIR = Path(__file__).parents[1] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "prepare_qwen_tts_speaker_grid.py"
sys.path.insert(0, str(SCRIPTS_DIR))


class _SpeakerGridScript(Protocol):
    dynamic_home: Callable[[], Path]

    def parse_args(self, argv: Sequence[str] | None = None) -> argparse.Namespace: ...

    def write_role_speaker_manifest(
        self,
        root: Path,
        *,
        text_count: int,
        speaker_ids: tuple[str, ...],
    ) -> Path: ...


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_qwen_tts_speaker_grid", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load script: {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


speaker_grid = cast(_SpeakerGridScript, cast(object, _load_script()))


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


def test_writes_default_role_speaker_manifest(tmp_path: Path) -> None:
    path = speaker_grid.write_role_speaker_manifest(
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
