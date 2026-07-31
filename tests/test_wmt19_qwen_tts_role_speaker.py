from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

from anydataset.types import Modality, Role, TextItem, TextMeta, TextView

SCRIPTS_DIR = Path(__file__).parents[1] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "prepare_wmt19_qwen_tts_role_speaker.py"
sys.path.insert(0, str(SCRIPTS_DIR))


class _RoleSpeakerScript(Protocol):
    DEFAULT_ROLES: tuple[Role, ...]

    def parse_args(self, argv: Sequence[str] | None = None) -> argparse.Namespace: ...

    def configure_args(self, args: argparse.Namespace) -> None: ...

    def load_options(self, args: argparse.Namespace) -> dict[str, object]: ...

    def role_speaker_task(
        self,
        flat_index: int,
        *,
        roles: tuple[Role, ...],
        speaker_ids: tuple[str, ...],
    ): ...

    def write_manifest(self, args: argparse.Namespace) -> None: ...

    class RoleSpeakerDataset:
        def __init__(
            self,
            dataset,
            *,
            offset: int,
            limit: int,
            roles: tuple[Role, ...],
            speaker_ids: tuple[str, ...],
        ) -> None: ...


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "prepare_wmt19_qwen_tts_role_speaker", SCRIPT_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load script: {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = cast(_RoleSpeakerScript, cast(object, _load_script()))


def _sample(source: str, target: str):
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: source}),
        (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: target}),
    }


def test_role_speaker_task_orders_roles_then_speakers() -> None:
    roles = (Role.SOURCE, Role.TARGET)
    speakers = ("vivian", "ryan")

    tasks = [
        script.role_speaker_task(index, roles=roles, speaker_ids=speakers)
        for index in range(8)
    ]

    assert [(task.source_index, task.role, task.speaker_id) for task in tasks] == [
        (0, Role.SOURCE, "vivian"),
        (0, Role.SOURCE, "ryan"),
        (0, Role.TARGET, "vivian"),
        (0, Role.TARGET, "ryan"),
        (1, Role.SOURCE, "vivian"),
        (1, Role.SOURCE, "ryan"),
        (1, Role.TARGET, "vivian"),
        (1, Role.TARGET, "ryan"),
    ]


def test_role_speaker_dataset_projects_offset_role_and_speaker() -> None:
    dataset = [_sample("s0", "t0"), _sample("s1", "t1"), _sample("s2", "t2")]
    view = script.RoleSpeakerDataset(
        dataset,
        offset=1,
        limit=2,
        roles=(Role.SOURCE, Role.TARGET),
        speaker_ids=("vivian", "ryan"),
    )

    assert len(view) == 8
    first = view[0][Role.DEFAULT, Modality.TEXT]
    third = view[2][Role.DEFAULT, Modality.TEXT]
    last = view[7][Role.DEFAULT, Modality.TEXT]

    assert first.views[TextView.TEXT] == "s1"
    assert first.views[TextView.SPEAKERS] == "vivian"
    assert first.meta[TextMeta.SOURCE_INDEX] == 1
    assert third.views[TextView.TEXT] == "t1"
    assert third.views[TextView.SPEAKERS] == "vivian"
    assert last.views[TextView.TEXT] == "t2"
    assert last.views[TextView.SPEAKERS] == "ryan"
    assert last.meta[TextMeta.SOURCE_INDEX] == 2


def test_write_manifest_uses_available_source_count(tmp_path: Path, monkeypatch) -> None:
    args = script.parse_args([
        "--root",
        str(tmp_path / "wmt19"),
        "--output-dir",
        str(tmp_path / "out"),
        "--offset",
        "1",
        "--limit",
        "10",
    ])
    script.configure_args(args)
    monkeypatch.setattr(
        script,
        "StoreFactory",
        lambda _root, _split, **_kwargs: lambda: [
            _sample("s0", "t0"),
            _sample("s1", "t1"),
            _sample("s2", "t2"),
        ],
    )

    script.write_manifest(args)

    manifest = json.loads(args.manifest_path.read_text(encoding="utf-8"))
    lines = args.manifest_jsonl_path.read_text(encoding="utf-8").splitlines()
    assert manifest["source_count"] == 2
    assert manifest["flat_sample_count"] == 8
    assert len(manifest["entries"]) == 8
    assert len(lines) == 8
    assert manifest["entries"][0] == {
        "flat_index": 0,
        "role": "source",
        "source_index": 1,
        "speaker_id": "vivian",
    }


def test_parse_args_defaults_to_two_roles_and_two_speakers(tmp_path: Path) -> None:
    args = script.parse_args([
        "--output-dir",
        str(tmp_path / "out"),
    ])

    assert args.roles == (Role.SOURCE, Role.TARGET)
    assert args.speaker_id == ["vivian", "ryan"]
    assert args.limit == 10_000
    assert args.audio_format == "opus"
    assert args.opus_compression_level == 0.8
    assert args.batch_size == 32
    assert args.num_workers == 4
    assert args.prefetch_factor == 2
    assert args.write_workers == 2
    assert args.write_prefetch == 4
    assert args.dtype == "bfloat16"


def test_load_options_maps_dtype_to_transformers_torch_dtype(tmp_path: Path) -> None:
    args = script.parse_args([
        "--output-dir",
        str(tmp_path / "out"),
        "--dtype",
        "bfloat16",
        "--attn-implementation",
        "flash_attention_2",
    ])

    options = script.load_options(args)

    assert "dtype" not in options
    assert str(options["torch_dtype"]) == "torch.bfloat16"
    assert options["attn_implementation"] == "flash_attention_2"
