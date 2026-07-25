from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol, cast

SCRIPTS_DIR = Path(__file__).parents[1] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "prepare_store_bicodec_sidecar.py"
sys.path.insert(0, str(SCRIPTS_DIR))


class _BiCodecSidecarScript(Protocol):
    TOKEN_DIR_NAME: str

    def parse_args(self, argv: Sequence[str] | None = None) -> argparse.Namespace: ...

    def configure_args(self, args: argparse.Namespace) -> None: ...

    def load_bicodec(self, args: argparse.Namespace): ...

    def token_path(self, token_dir: Path, flat_index: int) -> Path: ...

    def sample_row(self, flat_index: int, path: Path, output_dir: Path) -> dict[str, Any]: ...

    def build_metadata(
        self,
        args: argparse.Namespace,
        *,
        sample_count: int,
        encoded: int,
        reused: int,
    ) -> dict[str, Any]: ...


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_store_bicodec_sidecar", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load script: {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = cast(_BiCodecSidecarScript, cast(object, _load_script()))


def test_parse_args_keeps_bicodec_assets_in_anytrain(tmp_path: Path) -> None:
    args = script.parse_args([
        "--input-dir",
        str(tmp_path / "input"),
        "--output-dir",
        str(tmp_path / "out"),
        "--limit",
        "2",
    ])

    assert args.input_dir == tmp_path / "input"
    assert args.output_dir == tmp_path / "out"
    assert args.limit == 2
    assert not hasattr(args, "model_dir")
    assert not hasattr(args, "cache_dir")
    assert not hasattr(args, "local_files_only")
    assert args.ref_policy == "self"
    assert args.resume is True


def test_configure_args_resolves_sidecar_paths(tmp_path: Path) -> None:
    args = script.parse_args([
        "--input-dir",
        str(tmp_path / "input"),
        "--output-dir",
        str(tmp_path / "out"),
    ])

    script.configure_args(args)

    assert args.input_dir == (tmp_path / "input").resolve()
    assert args.output_dir == (tmp_path / "out").resolve()
    assert args.token_dir == args.output_dir / "tokens"
    assert args.samples_path == args.output_dir / "samples.jsonl"
    assert args.metadata_path == args.output_dir / "metadata.json"
    assert args.ready_path == args.output_dir / ".ready"


def test_load_bicodec_keeps_asset_resolution_in_anytrain(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls: list[dict[str, Any]] = []
    module = ModuleType("anytrain.codec.bicodec")

    class _BiCodec:
        @classmethod
        def from_pretrained(cls, **kwargs):
            calls.append(kwargs)
            return cls()

    module.BiCodec = _BiCodec
    monkeypatch.setitem(sys.modules, "anytrain.codec.bicodec", module)
    args = script.parse_args([
        "--input-dir",
        str(tmp_path / "input"),
        "--output-dir",
        str(tmp_path / "out"),
        "--device",
        "cpu",
    ])

    codec = script.load_bicodec(args)

    assert isinstance(codec, _BiCodec)
    assert calls == [{"device": "cpu"}]


def test_token_path_and_sample_row_are_stable(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    token_dir = output_dir / script.TOKEN_DIR_NAME
    path = script.token_path(token_dir, 42)

    assert path == token_dir / "000042.safetensors"
    assert script.sample_row(42, path, output_dir) == {
        "flat_index": 42,
        "token_path": "tokens/000042.safetensors",
    }


def test_build_metadata_keeps_sidecar_contract(tmp_path: Path) -> None:
    args = script.parse_args([
        "--input-dir",
        str(tmp_path / "input"),
        "--output-dir",
        str(tmp_path / "out"),
        "--no-resume",
    ])
    script.configure_args(args)

    metadata = script.build_metadata(args, sample_count=8, encoded=6, reused=2)

    assert metadata == {
        "codec": "bicodec",
        "encoded": 6,
        "format": "bicodec_sidecar_v1",
        "input_dir": str((tmp_path / "input").resolve()),
        "metadata": "metadata.json",
        "ref_policy": "self",
        "resume": False,
        "reused": 2,
        "sample_count": 8,
        "samples": "samples.jsonl",
        "split": "train",
        "token_dir": "tokens",
    }
